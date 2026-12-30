#include "models/weights_io.hpp"
#include "cuda/runtime.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mdit::models {
namespace {

TensorDType parse_dtype(const std::string &s) {
  if (s == "BF16") return TensorDType::BF16;
  if (s == "F16") return TensorDType::F16;
  if (s == "F32") return TensorDType::F32;
  if (s == "F64") return TensorDType::F64;
  if (s == "U8") return TensorDType::U8;
  if (s == "I8") return TensorDType::I8;
  if (s == "I32") return TensorDType::I32;
  if (s == "I64") return TensorDType::I64;
  if (s == "F8_E4M3") return TensorDType::F8_E4M3;
  if (s == "F8_E5M2") return TensorDType::F8_E5M2;
  return TensorDType::UNKNOWN;
}

// Minimal fast JSON reader specialized for SafeTensors headers.
class JsonCursor {
public:
  JsonCursor(const char *data, std::size_t len) : p_(data), end_(data + len) {}

  void skip_ws() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) {
      ++p_;
    }
  }

  char peek() {
    skip_ws();
    return (p_ < end_) ? *p_ : '\0';
  }

  void expect(char c) {
    skip_ws();
    if (p_ >= end_ || *p_ != c) {
      throw std::runtime_error(std::string("SafeTensors JSON expected '") + c + "'");
    }
    ++p_;
  }

  std::string read_string() {
    expect('"');
    std::string out;
    while (p_ < end_ && *p_ != '"') {
      if (*p_ == '\\') {
        ++p_;
        if (p_ >= end_) {
          throw std::runtime_error("SafeTensors JSON truncated escape");
        }
        switch (*p_) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          // Skip \uXXXX escape (only appears in __metadata__ strings).
          if (end_ - p_ >= 5) {
            p_ += 4;
          }
          out.push_back('?');
          break;
        }
        default: out.push_back(*p_); break;
        }
        ++p_;
      } else {
        out.push_back(*p_++);
      }
    }
    expect('"');
    return out;
  }

  std::int64_t read_int() {
    skip_ws();
    bool neg = false;
    if (p_ < end_ && *p_ == '-') {
      neg = true;
      ++p_;
    }
    if (p_ >= end_ || !std::isdigit(static_cast<unsigned char>(*p_))) {
      throw std::runtime_error("SafeTensors JSON expected integer");
    }
    std::int64_t val = 0;
    while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) {
      val = val * 10 + (*p_ - '0');
      ++p_;
    }
    return neg ? -val : val;
  }

  void skip_value() {
    const char c = peek();
    if (c == '"') {
      (void)read_string();
    } else if (c == '{') {
      ++p_;
      if (peek() == '}') {
        ++p_;
        return;
      }
      while (true) {
        (void)read_string();
        expect(':');
        skip_value();
        if (peek() == ',') {
          ++p_;
        } else {
          break;
        }
      }
      expect('}');
    } else if (c == '[') {
      ++p_;
      if (peek() == ']') {
        ++p_;
        return;
      }
      while (true) {
        skip_value();
        if (peek() == ',') {
          ++p_;
        } else {
          break;
        }
      }
      expect(']');
    } else {
      while (p_ < end_ && *p_ != ',' && *p_ != '}' && *p_ != ']' &&
             *p_ != ' ' && *p_ != '\t' && *p_ != '\r' && *p_ != '\n') {
        ++p_;
      }
    }
  }

private:
  const char *p_;
  const char *end_;
};

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string &s) {
  if (s.empty()) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(),
                                    static_cast<int>(s.size()), nullptr, 0);
  std::wstring out(static_cast<std::size_t>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()),
                      out.data(), n);
  return out;
}
#endif

template <typename T>
void ensure_buf(gpu::DeviceBuffer<T> &buf, DeviceId dev, std::size_t count) {
  if (buf.size() < count) {
    buf = gpu::DeviceBuffer<T>(dev, count);
  }
}

using mdit::bf16_bits_to_float;
using mdit::f16_bits_to_float;
using mdit::float_to_bf16_bits;
using mdit::float_to_f16_bits;

bool ends_with(const std::string &s, const std::string &suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

void ensure_pinned(gpu::PinnedBuffer<std::byte> &buf, std::size_t nbytes) {
  if (buf.size() < nbytes) {
    buf = gpu::PinnedBuffer<std::byte>(nbytes);
  }
}

void wait_pinned_dma(WeightLoadScratch &scratch) {
  if (scratch.pinned_dma_done) {
    scratch.pinned_dma_done->synchronize();
  }
}

void mark_pinned_dma(DeviceId dev, cudaStream_t stream,
                     WeightLoadScratch &scratch) {
  if (!scratch.pinned_dma_done) {
    scratch.pinned_dma_done = std::make_unique<gpu::Event>(dev);
  }
  scratch.pinned_dma_done->record(stream);
}

// Fast PCIe DMA H2D upload via reusable pinned staging buffer with Event-only
// synchronization (overlaps CPU memcpy with GPU dequant/LoRA/requant kernels!).
void upload_via_pinned(DeviceId dev, cudaStream_t stream, void *dst_dev,
                       const void *src_host, std::size_t nbytes,
                       WeightLoadScratch &scratch) {
  constexpr std::size_t CHUNK = 64ULL * 1024ULL * 1024ULL;
  const std::size_t stage_cap = std::min(nbytes, CHUNK);
  wait_pinned_dma(scratch);
  ensure_pinned(scratch.pinned_h2d, stage_cap);
  auto *dst = static_cast<std::byte *>(dst_dev);
  const auto *src = static_cast<const std::byte *>(src_host);
  std::size_t off = 0;
  while (off < nbytes) {
    if (off > 0) {
      wait_pinned_dma(scratch);
    }
    const std::size_t cur = std::min(nbytes - off, stage_cap);
    std::memcpy(scratch.pinned_h2d.data(), src + off, cur);
    gpu::check_cuda(cudaMemcpyAsync(dst + off, scratch.pinned_h2d.data(), cur,
                                    cudaMemcpyHostToDevice, stream),
                    "Pinned H2D chunk copy");
    mark_pinned_dma(dev, stream, scratch);
    off += cur;
  }
}

void apply_lora_entries_to_f32(DeviceId dev, cublasHandle_t blas,
                               cudaStream_t stream, float *d_weight_f32,
                               int out_features, int in_features,
                               const std::vector<LoraEntry> &entries,
                               WeightLoadScratch &scratch) {
  std::size_t total_bytes = 0;
  for (const LoraEntry &e : entries) {
    const std::size_t ab = e.file->data(e.a_key).size();
    const std::size_t bb = e.file->data(e.b_key).size();
    total_bytes += ((ab + 15U) & ~15U) + ((bb + 15U) & ~15U);
  }
  ensure_buf(scratch.lora_buf, dev, total_bytes);
  wait_pinned_dma(scratch);
  ensure_pinned(scratch.pinned_h2d, total_bytes);
  std::vector<gpu::LoraDevicePatch> patches;
  patches.reserve(entries.size());
  std::size_t offset = 0;
  for (const LoraEntry &e : entries) {
    const auto a_span = e.file->data(e.a_key);
    const auto b_span = e.file->data(e.b_key);
    const std::size_t a_off = offset;
    std::memcpy(scratch.pinned_h2d.data() + a_off, a_span.data(), a_span.size());
    offset += (a_span.size() + 15U) & ~15U;
    const std::size_t b_off = offset;
    std::memcpy(scratch.pinned_h2d.data() + b_off, b_span.data(), b_span.size());
    offset += (b_span.size() + 15U) & ~15U;
    patches.push_back(gpu::LoraDevicePatch{scratch.lora_buf.data() + a_off,
                                           scratch.lora_buf.data() + b_off,
                                           e.dtype, e.rank, e.scale});
  }
  gpu::check_cuda(cudaMemcpyAsync(scratch.lora_buf.data(),
                                  scratch.pinned_h2d.data(), total_bytes,
                                  cudaMemcpyHostToDevice, stream),
                  "Batched pinned H2D LoRA tensors");
  mark_pinned_dma(dev, stream, scratch);
  gpu::accumulate_loras_into_f32(blas, stream, d_weight_f32, patches,
                                 out_features, in_features);
}

} // namespace

namespace {

void read_file_exact_at(
#ifdef _WIN32
    void *file_handle,
#else
    int fd,
#endif
    std::size_t file_offset, void *dst, std::size_t nbytes,
    const std::string &path) {
  auto *out = static_cast<std::byte *>(dst);
  std::size_t done = 0;
  while (done < nbytes) {
    const std::size_t off = file_offset + done;
    const std::size_t rem = nbytes - done;
#ifdef _WIN32
    const DWORD chunk =
        static_cast<DWORD>(std::min<std::size_t>(rem, 64ULL * 1024ULL * 1024ULL));
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFULL);
    ov.OffsetHigh = static_cast<DWORD>(off >> 32);
    DWORD got = 0;
    if (!ReadFile(static_cast<HANDLE>(file_handle), out + done, chunk, &got,
                  &ov) ||
        got == 0) {
      throw std::runtime_error("ReadFile failed for SafeTensors file: " + path);
    }
    done += static_cast<std::size_t>(got);
#else
    const ssize_t got = ::pread(fd, out + done, rem, static_cast<off_t>(off));
    if (got <= 0) {
      throw std::runtime_error("pread failed for SafeTensors file: " + path);
    }
    done += static_cast<std::size_t>(got);
#endif
  }
}

} // namespace

// ============================================================================
// SafeTensorsFile
// ============================================================================

SafeTensorsFile::SafeTensorsFile(const std::string &path)
    : SafeTensorsFile(path, true) {}

SafeTensorsFile::SafeTensorsFile(const std::string &path, bool map_file)
    : path_(path) {
#ifdef _WIN32
  const std::wstring wpath = utf8_to_wide(path);
  HANDLE fh = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                          OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
  if (fh == INVALID_HANDLE_VALUE) {
    throw std::runtime_error("Failed to open SafeTensors file: " + path);
  }
  LARGE_INTEGER fsz{};
  if (!GetFileSizeEx(fh, &fsz) || fsz.QuadPart < 8) {
    CloseHandle(fh);
    throw std::runtime_error("Invalid SafeTensors file size: " + path);
  }
  file_size_ = static_cast<std::size_t>(fsz.QuadPart);
  file_handle_ = fh;
  if (map_file) {
    HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mh == nullptr) {
      close();
      throw std::runtime_error("CreateFileMappingW failed for: " + path);
    }
    void *view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
      CloseHandle(mh);
      close();
      throw std::runtime_error("MapViewOfFile failed for: " + path);
    }
    map_handle_ = mh;
    mapped_ = static_cast<const std::byte *>(view);
  }
#else
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) {
    throw std::runtime_error("Failed to open SafeTensors file: " + path);
  }
  struct stat st{};
  if (::fstat(fd_, &st) != 0 || st.st_size < 8) {
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("Invalid SafeTensors file size: " + path);
  }
  file_size_ = static_cast<std::size_t>(st.st_size);
  if (map_file) {
    void *view = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (view == MAP_FAILED) {
      ::close(fd_);
      fd_ = -1;
      throw std::runtime_error("mmap failed for: " + path);
    }
    mapped_ = static_cast<const std::byte *>(view);
  }
#endif

  std::uint64_t header_len = 0;
  if (mapped_ != nullptr) {
    std::memcpy(&header_len, mapped_, sizeof(header_len));
  } else {
    read_file_exact_at(
#ifdef _WIN32
        file_handle_,
#else
        fd_,
#endif
        0U, &header_len, sizeof(header_len), path_);
  }
  if (header_len + 8U > file_size_) {
    close();
    throw std::runtime_error("Corrupt SafeTensors header length in: " + path);
  }
  data_base_ = 8U + static_cast<std::size_t>(header_len);
  if (mapped_ != nullptr) {
    parse_header(reinterpret_cast<const char *>(mapped_ + 8U),
                 static_cast<std::size_t>(header_len));
  } else {
    std::string hdr(static_cast<std::size_t>(header_len), '\0');
    read_file_exact_at(
#ifdef _WIN32
        file_handle_,
#else
        fd_,
#endif
        8U, hdr.data(), hdr.size(), path_);
    parse_header(hdr.data(), hdr.size());
  }
}

SafeTensorsFile::~SafeTensorsFile() { close(); }

SafeTensorsFile::SafeTensorsFile(SafeTensorsFile &&other) noexcept
    : path_(std::move(other.path_)), mapped_(other.mapped_),
      file_size_(other.file_size_), data_base_(other.data_base_),
#ifdef _WIN32
      file_handle_(other.file_handle_), map_handle_(other.map_handle_),
#else
      fd_(other.fd_),
#endif
      tensors_(std::move(other.tensors_)),
      metadata_(std::move(other.metadata_)) {
  other.mapped_ = nullptr;
  other.file_size_ = 0;
  other.data_base_ = 0;
#ifdef _WIN32
  other.file_handle_ = nullptr;
  other.map_handle_ = nullptr;
#else
  other.fd_ = -1;
#endif
}

SafeTensorsFile &SafeTensorsFile::operator=(SafeTensorsFile &&other) noexcept {
  if (this != &other) {
    close();
    path_ = std::move(other.path_);
    mapped_ = other.mapped_;
    file_size_ = other.file_size_;
    data_base_ = other.data_base_;
#ifdef _WIN32
    file_handle_ = other.file_handle_;
    map_handle_ = other.map_handle_;
    other.file_handle_ = nullptr;
    other.map_handle_ = nullptr;
#else
    fd_ = other.fd_;
    other.fd_ = -1;
#endif
    tensors_ = std::move(other.tensors_);
    metadata_ = std::move(other.metadata_);
    other.mapped_ = nullptr;
    other.file_size_ = 0;
    other.data_base_ = 0;
  }
  return *this;
}

void SafeTensorsFile::close() noexcept {
#ifdef _WIN32
  if (mapped_ != nullptr) {
    UnmapViewOfFile(mapped_);
    mapped_ = nullptr;
  }
  if (map_handle_ != nullptr) {
    CloseHandle(static_cast<HANDLE>(map_handle_));
    map_handle_ = nullptr;
  }
  if (file_handle_ != nullptr) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
#else
  if (mapped_ != nullptr) {
    ::munmap(const_cast<std::byte *>(mapped_), file_size_);
    mapped_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
#endif
}

void SafeTensorsFile::parse_header(const char *json, std::size_t len) {
  JsonCursor cur(json, len);
  cur.expect('{');
  if (cur.peek() == '}') {
    return;
  }
  while (true) {
    std::string key = cur.read_string();
    cur.expect(':');
    if (key == "__metadata__") {
      if (cur.peek() == '{') {
        cur.expect('{');
        if (cur.peek() != '}') {
          while (true) {
            std::string mk = cur.read_string();
            cur.expect(':');
            if (cur.peek() == '"') {
              metadata_.emplace(std::move(mk), cur.read_string());
            } else {
              cur.skip_value();
            }
            if (cur.peek() == ',') {
              cur.expect(',');
            } else {
              break;
            }
          }
        }
        cur.expect('}');
      } else {
        cur.skip_value();
      }
    } else {
      TensorMeta tm;
      cur.expect('{');
      while (true) {
        std::string field = cur.read_string();
        cur.expect(':');
        if (field == "dtype") {
          tm.dtype = parse_dtype(cur.read_string());
        } else if (field == "shape") {
          cur.expect('[');
          if (cur.peek() != ']') {
            while (true) {
              tm.shape.push_back(cur.read_int());
              if (cur.peek() == ',') {
                cur.expect(',');
              } else {
                break;
              }
            }
          }
          cur.expect(']');
        } else if (field == "data_offsets") {
          cur.expect('[');
          const std::size_t begin = static_cast<std::size_t>(cur.read_int());
          cur.expect(',');
          const std::size_t end = static_cast<std::size_t>(cur.read_int());
          cur.expect(']');
          if (end < begin || data_base_ + end > file_size_) {
            throw std::runtime_error("Out-of-bounds tensor offsets for " + key +
                                     " in " + path_);
          }
          tm.data_offset = begin;
          tm.nbytes = end - begin;
        } else {
          cur.skip_value();
        }
        if (cur.peek() == ',') {
          cur.expect(',');
        } else {
          break;
        }
      }
      cur.expect('}');
      tensors_.emplace(std::move(key), std::move(tm));
    }
    if (cur.peek() == ',') {
      cur.expect(',');
    } else {
      break;
    }
  }
  cur.expect('}');
}

bool SafeTensorsFile::has(const std::string &name) const {
  return tensors_.find(name) != tensors_.end();
}

const TensorMeta &SafeTensorsFile::meta(const std::string &name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) {
    throw std::runtime_error("Missing tensor '" + name + "' in " + path_);
  }
  return it->second;
}

std::span<const std::byte> SafeTensorsFile::data(const std::string &name) const {
  if (mapped_ == nullptr) {
    throw std::runtime_error("SafeTensorsFile::data() called on non-mapped file " +
                             path_ + " (use read_into instead)");
  }
  const TensorMeta &tm = meta(name);
  return {mapped_ + data_base_ + tm.data_offset, tm.nbytes};
}

void SafeTensorsFile::read_into(const std::string &name, void *dst,
                                std::size_t nbytes) const {
  read_slice_into(name, 0U, dst, nbytes);
}

void SafeTensorsFile::read_slice_into(const std::string &name,
                                      std::size_t byte_offset, void *dst,
                                      std::size_t nbytes) const {
  const TensorMeta &tm = meta(name);
  if (byte_offset > tm.nbytes || nbytes > tm.nbytes - byte_offset) {
    throw std::runtime_error("SafeTensorsFile::read_slice_into out-of-bounds for " +
                             name + " in " + path_);
  }
  if (nbytes == 0) {
    return;
  }
  if (mapped_ != nullptr) {
    std::memcpy(dst, mapped_ + data_base_ + tm.data_offset + byte_offset, nbytes);
  } else {
    read_file_exact_at(
#ifdef _WIN32
        file_handle_,
#else
        fd_,
#endif
        data_base_ + tm.data_offset + byte_offset, dst, nbytes, path_);
  }
}

std::vector<std::string> SafeTensorsFile::keys() const {
  std::vector<std::string> out;
  out.reserve(tensors_.size());
  for (const auto &kv : tensors_) {
    out.push_back(kv.first);
  }
  return out;
}

float SafeTensorsFile::read_scalar_f32(const std::string &name) const {
  const TensorMeta &tm = meta(name);
  std::byte raw[8]{};
  const std::size_t want = std::min<std::size_t>(tm.nbytes, sizeof(raw));
  read_into(name, raw, want);
  if (tm.dtype == TensorDType::F32 && want >= 4) {
    float v = 0.0F;
    std::memcpy(&v, raw, sizeof(v));
    return v;
  }
  if (tm.dtype == TensorDType::BF16 && want >= 2) {
    std::uint16_t b = 0;
    std::memcpy(&b, raw, sizeof(b));
    return bf16_bits_to_float(b);
  }
  if (tm.dtype == TensorDType::F16 && want >= 2) {
    std::uint16_t h = 0;
    std::memcpy(&h, raw, sizeof(h));
    return f16_bits_to_float(h);
  }
  if (tm.dtype == TensorDType::F64 && want >= 8) {
    double d = 0.0;
    std::memcpy(&d, raw, sizeof(d));
    return static_cast<float>(d);
  }
  throw std::runtime_error("Unsupported scalar dtype for tensor " + name);
}

// ============================================================================
// LoraIndex
// ============================================================================

LoraIndex::LoraIndex(const std::vector<LoraSpec> &specs,
                     KeyNormalizer normalize_key) {
  for (const LoraSpec &spec : specs) {
    if (spec.strength == 0.0F || spec.path.empty()) {
      continue;
    }
    auto st = std::make_unique<SafeTensorsFile>(spec.path);
    const SafeTensorsFile *st_ptr = st.get();
    const auto all_keys = st->keys();
    for (const std::string &k : all_keys) {
      std::string raw_base;
      std::string b_key;
      if (ends_with(k, ".lora_A.weight")) {
        raw_base = k.substr(0, k.size() - std::strlen(".lora_A.weight"));
        b_key = raw_base + ".lora_B.weight";
      } else if (ends_with(k, ".lora_A")) {
        raw_base = k.substr(0, k.size() - std::strlen(".lora_A"));
        b_key = raw_base + ".lora_B";
      } else if (ends_with(k, ".lora_down.weight")) {
        raw_base = k.substr(0, k.size() - std::strlen(".lora_down.weight"));
        b_key = raw_base + ".lora_up.weight";
      } else {
        continue;
      }
      if (!st->has(b_key)) {
        continue;
      }
      const TensorMeta &am = st->meta(k);
      const TensorMeta &bm = st->meta(b_key);
      if (am.shape.size() != 2 || bm.shape.size() != 2 ||
          am.shape[0] != bm.shape[1]) {
        throw std::runtime_error("Mismatched LoRA shapes for " + k + " in " +
                                 spec.path);
      }
      if (am.dtype != bm.dtype) {
        throw std::runtime_error("Mismatched LoRA dtypes for " + k + " in " +
                                 spec.path);
      }
      if (am.dtype != TensorDType::F16 && am.dtype != TensorDType::BF16 &&
          am.dtype != TensorDType::F32) {
        throw std::runtime_error("Unsupported LoRA dtype for " + k + " in " +
                                 spec.path);
      }
      const TensorDType ldt = am.dtype;

      const int rank = static_cast<int>(am.shape[0]);
      float scale = spec.strength;
      const std::string alpha_key = raw_base + ".alpha";
      if (st->has(alpha_key)) {
        const float alpha = st->read_scalar_f32(alpha_key);
        scale *= alpha / static_cast<float>(rank);
      }

      const std::string canonical =
          normalize_key ? normalize_key(raw_base) : raw_base;
      entries_[canonical].push_back(
          LoraEntry{st_ptr, k, b_key, ldt, rank, scale});
    }
    files_.push_back(std::move(st));
  }
}

const std::vector<LoraEntry> *
LoraIndex::find(const std::string &canonical_key) const {
  auto it = entries_.find(canonical_key);
  return (it == entries_.end()) ? nullptr : &it->second;
}

// ============================================================================
// GPU Weight Loaders
// ============================================================================

gpu::DeviceBuffer<__nv_bfloat16>
load_bf16_tensor(DeviceId dev, cudaStream_t stream, const SafeTensorsFile &st,
                 const std::string &key) {
  const TensorMeta &tm = st.meta(key);
  std::vector<std::byte> raw_buf;
  const std::byte *src_ptr = nullptr;
  std::size_t src_bytes = tm.nbytes;
  if (st.is_mapped()) {
    const auto bytes = st.data(key);
    src_ptr = bytes.data();
    src_bytes = bytes.size();
  } else {
    raw_buf.resize(tm.nbytes);
    st.read_into(key, raw_buf.data(), tm.nbytes);
    src_ptr = raw_buf.data();
  }
  std::size_t elems = 1;
  for (std::int64_t d : tm.shape) {
    elems *= static_cast<std::size_t>(d);
  }
  gpu::DeviceBuffer<__nv_bfloat16> out(dev, elems);
  if (tm.dtype == TensorDType::BF16) {
    gpu::check_cuda(cudaMemcpyAsync(out.data(), src_ptr, src_bytes,
                                    cudaMemcpyHostToDevice, stream),
                    "Upload BF16 tensor " + key);
    if (!st.is_mapped()) {
      gpu::check_cuda(cudaStreamSynchronize(stream),
                      "Sync non-mapped BF16 upload " + key);
    }
    return out;
  }
  std::vector<std::uint16_t> host_bf16(elems);
  if (tm.dtype == TensorDType::F32) {
    const auto *src = reinterpret_cast<const float *>(src_ptr);
    for (std::size_t i = 0; i < elems; ++i) {
      host_bf16[i] = float_to_bf16_bits(src[i]);
    }
  } else if (tm.dtype == TensorDType::F16) {
    const auto *src = reinterpret_cast<const std::uint16_t *>(src_ptr);
    for (std::size_t i = 0; i < elems; ++i) {
      host_bf16[i] = float_to_bf16_bits(f16_bits_to_float(src[i]));
    }
  } else {
    throw std::runtime_error("Unsupported dtype for BF16 load: " + key);
  }
  gpu::check_cuda(cudaMemcpyAsync(out.data(), host_bf16.data(),
                                  host_bf16.size() * sizeof(std::uint16_t),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload converted BF16 tensor " + key);
  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync host temp BF16 upload " + key);
  return out;
}

std::vector<std::uint16_t> read_tensor_as_half_u16(const SafeTensorsFile &st,
                                                   const std::string &key,
                                                   gpu::HalfDType dtype) {
  const TensorMeta &tm = st.meta(key);
  std::vector<std::byte> raw_buf;
  const std::byte *src_ptr = nullptr;
  if (st.is_mapped()) {
    src_ptr = st.data(key).data();
  } else {
    raw_buf.resize(tm.nbytes);
    st.read_into(key, raw_buf.data(), tm.nbytes);
    src_ptr = raw_buf.data();
  }
  std::size_t elems = 1;
  for (std::int64_t d : tm.shape) {
    elems *= static_cast<std::size_t>(d);
  }
  std::vector<std::uint16_t> out(elems);
  const bool want_fp16 = (dtype == gpu::HalfDType::FP16);
  if ((!want_fp16 && tm.dtype == TensorDType::BF16) ||
      (want_fp16 && tm.dtype == TensorDType::F16)) {
    std::memcpy(out.data(), src_ptr, elems * sizeof(std::uint16_t));
    return out;
  }
  auto encode = [want_fp16](float v) noexcept -> std::uint16_t {
    return want_fp16 ? float_to_f16_bits(v) : float_to_bf16_bits(v);
  };
  if (tm.dtype == TensorDType::F32) {
    const auto *src = reinterpret_cast<const float *>(src_ptr);
    for (std::size_t i = 0; i < elems; ++i) {
      out[i] = encode(src[i]);
    }
  } else if (tm.dtype == TensorDType::BF16) {
    const auto *src = reinterpret_cast<const std::uint16_t *>(src_ptr);
    for (std::size_t i = 0; i < elems; ++i) {
      out[i] = encode(bf16_bits_to_float(src[i]));
    }
  } else if (tm.dtype == TensorDType::F16) {
    const auto *src = reinterpret_cast<const std::uint16_t *>(src_ptr);
    for (std::size_t i = 0; i < elems; ++i) {
      out[i] = encode(f16_bits_to_float(src[i]));
    }
  } else {
    throw std::runtime_error("Unsupported dtype for half load: " + key);
  }
  return out;
}

gpu::DeviceBuffer<std::uint16_t>
load_half_tensor_u16(DeviceId dev, cudaStream_t stream,
                     const SafeTensorsFile &st, const std::string &key,
                     gpu::HalfDType dtype) {
  const TensorMeta &tm = st.meta(key);
  const auto bytes = st.data(key);
  std::size_t elems = 1;
  for (std::int64_t d : tm.shape) {
    elems *= static_cast<std::size_t>(d);
  }
  gpu::DeviceBuffer<std::uint16_t> out(dev, elems);
  const bool want_fp16 = (dtype == gpu::HalfDType::FP16);
  if ((!want_fp16 && tm.dtype == TensorDType::BF16) ||
      (want_fp16 && tm.dtype == TensorDType::F16)) {
    gpu::check_cuda(cudaMemcpyAsync(out.data(), bytes.data(), bytes.size(),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload half tensor " + key);
    return out;
  }
  const auto host_half = read_tensor_as_half_u16(st, key, dtype);
  gpu::check_cuda(cudaMemcpyAsync(out.data(), host_half.data(),
                                  host_half.size() * sizeof(std::uint16_t),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload converted half tensor " + key);
  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync host temp half upload " + key);
  return out;
}

gpu::DeviceBuffer<__nv_bfloat16>
load_bf16_linear_with_loras(DeviceId dev, cublasHandle_t blas,
                            cudaStream_t stream, const SafeTensorsFile &st,
                            const std::string &base_key,
                            const LoraIndex *loras,
                            WeightLoadScratch &scratch) {
  const std::string wkey = base_key + ".weight";
  auto w_bf16 = load_bf16_tensor(dev, stream, st, wkey);
  const auto *entries = (loras != nullptr) ? loras->find(base_key) : nullptr;
  if (entries == nullptr || entries->empty()) {
    return w_bf16;
  }
  const TensorMeta &tm = st.meta(wkey);
  if (tm.dtype != TensorDType::BF16 && tm.dtype != TensorDType::F16 &&
      tm.dtype != TensorDType::F32) {
    throw std::runtime_error(
        "In-weight LoRA merging is only permitted for floating-point weights: " +
        wkey);
  }
  const int out_f = static_cast<int>(tm.shape[0]);
  const int in_f = static_cast<int>(tm.shape[1]);
  const std::size_t elems =
      static_cast<std::size_t>(out_f) * static_cast<std::size_t>(in_f);
  ensure_buf(scratch.f32_w, dev, elems);
  gpu::cast_bf16_to_f32(stream, w_bf16.data(), scratch.f32_w.data(), elems);
  apply_lora_entries_to_f32(dev, blas, stream, scratch.f32_w.data(), out_f,
                            in_f, *entries, scratch);
  gpu::cast_f32_to_bf16(stream, scratch.f32_w.data(), w_bf16.data(), elems);
  return w_bf16;
}

gpu::Nvfp4PreparedWeight
load_nvfp4_linear(DeviceId dev, cudaStream_t stream, const SafeTensorsFile &st,
                  const std::string &base_key, gpu::Nvfp4LinearMode act_mode,
                  WeightLoadScratch &scratch) {
  const std::string wkey = base_key + ".weight";
  const std::string skey = base_key + ".weight_scale";
  const std::string s2key = base_key + ".weight_scale_2";

  const TensorMeta &wm = st.meta(wkey);
  if (wm.dtype != TensorDType::U8 || wm.shape.size() != 2) {
    throw std::runtime_error("Expected U8 2D NVFP4 weight for " + wkey);
  }
  const int out_f = static_cast<int>(wm.shape[0]);
  const int in_f = static_cast<int>(wm.shape[1]) * 2;
  const float scale_2 = st.read_scalar_f32(s2key);

  const auto w_span = st.data(wkey);
  const auto s_span = st.data(skey);
  const std::size_t linear_scale_bytes =
      static_cast<std::size_t>(out_f) * static_cast<std::size_t>(in_f / 16);

  gpu::DeviceBuffer<std::uint8_t> packed_buf(dev, w_span.size());
  gpu::DeviceBuffer<std::uint8_t> scales_buf(dev, linear_scale_bytes);
  ensure_buf(scratch.u8_tmp, dev, s_span.size());

  upload_via_pinned(dev, stream, packed_buf.data(), w_span.data(),
                    w_span.size(), scratch);
  // ComfyUI comfy_kitchen stores NVFP4 with hi_first=True; convert to SM120 lo_first.
  gpu::swap_nvfp4_nibbles_inplace(stream, packed_buf.data(), w_span.size());
  upload_via_pinned(dev, stream, scratch.u8_tmp.data(), s_span.data(),
                    s_span.size(), scratch);

  // ComfyUI stores scales in 128x4 blocked layout; unblock to row-major [out, in/16].
  gpu::unblock_comfy_scales_e4m3(stream, scratch.u8_tmp.data(),
                                 scales_buf.data(), out_f, in_f / 16);

  return gpu::prepare_nvfp4_weight(dev, stream, act_mode, packed_buf,
                                   scales_buf, scale_2, in_f, out_f);
}

bool has_active_bf16_loras(const std::vector<Bf16LoraPatch> &patches) noexcept {
  for (const auto &lp : patches) {
    if (lp.rank > 0 && lp.scale != 0.0F) {
      return true;
    }
  }
  return false;
}

std::vector<Bf16LoraPatch>
load_bf16_lora_patches(DeviceId dev, cudaStream_t stream,
                       const LoraIndex *loras, const std::string &base_key,
                       int in_features, int out_features, int row_offset) {
  std::vector<Bf16LoraPatch> out;
  if (loras == nullptr) {
    return out;
  }
  const auto *entries = loras->find(base_key);
  if (entries == nullptr || entries->empty()) {
    return out;
  }
  out.reserve(entries->size());
  for (const LoraEntry &e : *entries) {
    const auto &a_meta = e.file->meta(e.a_key);
    const auto &b_meta = e.file->meta(e.b_key);
    if (a_meta.shape.size() != 2 || b_meta.shape.size() != 2 ||
        static_cast<int>(a_meta.shape[0]) != e.rank ||
        static_cast<int>(a_meta.shape[1]) != in_features ||
        static_cast<int>(b_meta.shape[1]) != e.rank ||
        static_cast<int>(b_meta.shape[0]) <= 0 ||
        row_offset < 0 ||
        row_offset + static_cast<int>(b_meta.shape[0]) > out_features) {
      throw std::runtime_error("LoRA dimensions incompatible with " + base_key);
    }
    Bf16LoraPatch lp;
    lp.rank = e.rank;
    lp.cap_rank = e.rank;
    lp.row_offset = row_offset;
    lp.out_slice = static_cast<int>(b_meta.shape[0]);
    lp.scale = e.scale;
    lp.a = load_bf16_tensor(dev, stream, *e.file, e.a_key);
    lp.b = load_bf16_tensor(dev, stream, *e.file, e.b_key);
    out.push_back(std::move(lp));
  }
  return out;
}

void apply_bf16_loras(cublasHandle_t blas, cudaStream_t stream,
                      const std::vector<Bf16LoraPatch> &patches,
                      const __nv_bfloat16 *x_in, __nv_bfloat16 *y_io,
                      __nv_bfloat16 *lora_mid, int rows, int in_f, int out_f) {
  if (!has_active_bf16_loras(patches) || rows <= 0) {
    return;
  }
  gpu::check_cublas(cublasSetStream(blas, stream),
                    "Set cuBLAS stream for BF16 runtime LoRA");
  const float one = 1.0F;
  const float zero = 0.0F;
  for (const auto &lp : patches) {
    if (lp.rank <= 0 || lp.scale == 0.0F) {
      continue;
    }
    const int slice = (lp.out_slice > 0) ? lp.out_slice : out_f;
    gpu::check_cublas(
        cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, lp.rank, rows, in_f, &one,
                     lp.a.data(), CUDA_R_16BF, in_f, x_in, CUDA_R_16BF, in_f,
                     &zero, lora_mid, CUDA_R_16BF, lp.rank, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT),
        "BF16 runtime LoRA A GEMM");
    const float alpha = lp.scale;
    gpu::check_cublas(
        cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, slice, rows, lp.rank,
                     &alpha, lp.b.data(), CUDA_R_16BF, lp.rank, lora_mid,
                     CUDA_R_16BF, lp.rank, &one, y_io + lp.row_offset,
                     CUDA_R_16BF, out_f, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT),
        "BF16 runtime LoRA B GEMM");
  }
}

namespace {

gpu::Nvfp4PreparedWeight
quantize_dev_f32_to_nvfp4(DeviceId dev, cudaStream_t stream,
                          const float *d_src_f32, int rows, int cols,
                          gpu::Nvfp4LinearMode mode, WeightLoadScratch &scratch) {
  ensure_buf(scratch.d_scale_2, dev, 1);
  if (scratch.pinned_scale_2.size() < 1) {
    scratch.pinned_scale_2 = gpu::PinnedBuffer<float>(1);
  }
  gpu::DeviceBuffer<std::uint8_t> packed(
      dev, static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2));
  gpu::DeviceBuffer<std::uint8_t> scales(
      dev, static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16));
  gpu::quantize_f32_to_nvfp4(stream, d_src_f32, packed.data(), scales.data(),
                             scratch.d_scale_2.data(), rows, cols);
  gpu::check_cuda(cudaMemcpyAsync(scratch.pinned_scale_2.data(),
                                  scratch.d_scale_2.data(), sizeof(float),
                                  cudaMemcpyDeviceToHost, stream),
                  "Copy LoRA NVFP4 scale_2");
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync LoRA NVFP4 scale_2");
  const float s2 = scratch.pinned_scale_2.data()[0];

  return gpu::prepare_nvfp4_weight(dev, stream, mode, packed, scales, s2, cols,
                                   rows);
}

template <std::size_t N>
Nvfp4LoraGroup<N>
load_nvfp4_lora_group_impl(DeviceId dev, cudaStream_t stream,
                           const std::array<std::string, N> &base_keys,
                           int in_features,
                           const std::array<int, N> &out_features,
                           const std::array<gpu::Nvfp4LinearMode, N> &b_modes,
                           const LoraIndex *loras, WeightLoadScratch &scratch) {
  Nvfp4LoraGroup<N> grp;
  if (loras == nullptr) {
    return grp;
  }

  std::array<const std::vector<LoraEntry> *, N> entry_lists{};
  int max_rank = 0;
  for (std::size_t t = 0; t < N; ++t) {
    entry_lists[t] = loras->find(base_keys[t]);
    if (entry_lists[t] == nullptr || entry_lists[t]->empty()) {
      continue;
    }
    int sum_r = 0;
    for (const LoraEntry &e : *entry_lists[t]) {
      sum_r += ((e.rank + 15) / 16) * 16;
    }
    max_rank = std::max(max_rank, sum_r);
  }
  if (max_rank == 0) {
    return grp;
  }

  // Align padded_rank to 128 so both W4A4 (BK=128) and W4A8 (BK=64) fused
  // LoRA-B kernels always hit their fastest full-tile paths!
  const int padded_rank = ((max_rank + 127) / 128) * 128;
  grp.padded_rank = padded_rank;

  const std::size_t a_elems = static_cast<std::size_t>(N) *
                              static_cast<std::size_t>(padded_rank) *
                              static_cast<std::size_t>(in_features);
  ensure_buf(scratch.f32_lora_a, dev, a_elems);
  ensure_buf(scratch.d_sum_sq, dev, 1);
  gpu::check_cuda(
      cudaMemsetAsync(scratch.f32_lora_a.data(), 0, a_elems * sizeof(float),
                      stream),
      "Zero GPU LoRA A fused buffer");

  for (std::size_t t = 0; t < N; ++t) {
    if (entry_lists[t] == nullptr || entry_lists[t]->empty()) {
      grp.active[t] = false;
      continue;
    }
    grp.active[t] = true;
    const int out_f = out_features[t];
    const std::size_t b_elems =
        static_cast<std::size_t>(out_f) * static_cast<std::size_t>(padded_rank);
    ensure_buf(scratch.f32_w, dev, b_elems);
    gpu::check_cuda(
        cudaMemsetAsync(scratch.f32_w.data(), 0, b_elems * sizeof(float),
                        stream),
        "Zero GPU LoRA B buffer");

    // Batch-upload all LoRA raw A/B tensors for target t in one pinned H2D DMA!
    std::size_t total_raw_bytes = 0;
    for (const LoraEntry &e : *entry_lists[t]) {
      const TensorMeta &am = e.file->meta(e.a_key);
      const TensorMeta &bm = e.file->meta(e.b_key);
      if (am.shape[1] != in_features || bm.shape[0] != out_f) {
        throw std::runtime_error("LoRA shape mismatch for " + base_keys[t]);
      }
      const std::size_t ab = e.file->data(e.a_key).size();
      const std::size_t bb = e.file->data(e.b_key).size();
      total_raw_bytes += ((ab + 15U) & ~15U) + ((bb + 15U) & ~15U);
    }
    ensure_buf(scratch.lora_buf, dev, total_raw_bytes);
    wait_pinned_dma(scratch);
    ensure_pinned(scratch.pinned_h2d, total_raw_bytes);

    struct SliceRef {
      std::size_t a_off;
      std::size_t b_off;
      TensorDType dtype;
      int rank;
      float scale;
    };
    std::vector<SliceRef> refs;
    refs.reserve(entry_lists[t]->size());
    std::size_t off = 0;
    for (const LoraEntry &e : *entry_lists[t]) {
      const auto a_span = e.file->data(e.a_key);
      const auto b_span = e.file->data(e.b_key);
      const std::size_t a_off = off;
      std::memcpy(scratch.pinned_h2d.data() + a_off, a_span.data(),
                  a_span.size());
      off += (a_span.size() + 15U) & ~15U;
      const std::size_t b_off = off;
      std::memcpy(scratch.pinned_h2d.data() + b_off, b_span.data(),
                  b_span.size());
      off += (b_span.size() + 15U) & ~15U;
      refs.push_back(SliceRef{a_off, b_off, e.dtype, e.rank, e.scale});
    }
    gpu::check_cuda(cudaMemcpyAsync(scratch.lora_buf.data(),
                                    scratch.pinned_h2d.data(), total_raw_bytes,
                                    cudaMemcpyHostToDevice, stream),
                    "Batched pinned H2D raw LoRA tensors");
    mark_pinned_dma(dev, stream, scratch);

    int r_off = 0;
    for (const SliceRef &ref : refs) {
      gpu::scatter_balanced_lora_gpu(
          stream, ref.dtype, scratch.lora_buf.data() + ref.a_off,
          scratch.lora_buf.data() + ref.b_off, scratch.f32_lora_a.data(),
          scratch.f32_w.data(), scratch.d_sum_sq.data(), ref.rank, in_features,
          out_f, static_cast<int>(t) * padded_rank + r_off, r_off, padded_rank,
          ref.scale);
      r_off += ((ref.rank + 15) / 16) * 16;
    }

    grp.b[t] = quantize_dev_f32_to_nvfp4(dev, stream, scratch.f32_w.data(),
                                         out_f, padded_rank, b_modes[t],
                                         scratch);
  }

  grp.a_fused = quantize_dev_f32_to_nvfp4(
      dev, stream, scratch.f32_lora_a.data(),
      static_cast<int>(N) * padded_rank, in_features, gpu::Nvfp4LinearMode::W4A8,
      scratch);
  return grp;
}

} // namespace

Nvfp4LoraLayer load_nvfp4_lora_layer(DeviceId dev, cudaStream_t stream,
                                     const std::string &base_key,
                                     int in_features, int out_features,
                                     gpu::Nvfp4LinearMode b_mode,
                                     const LoraIndex *loras,
                                     WeightLoadScratch &scratch) {
  auto grp = load_nvfp4_lora_group_impl<1>(dev, stream, {base_key}, in_features,
                                           {out_features}, {b_mode}, loras,
                                           scratch);
  Nvfp4LoraLayer out;
  out.padded_rank = grp.padded_rank;
  out.a = std::move(grp.a_fused);
  out.b = std::move(grp.b[0]);
  return out;
}

Nvfp4LoraGroup<2>
load_nvfp4_lora_group2(DeviceId dev, cudaStream_t stream,
                       const std::array<std::string, 2> &base_keys,
                       int in_features, const std::array<int, 2> &out_features,
                       const std::array<gpu::Nvfp4LinearMode, 2> &b_modes,
                       const LoraIndex *loras, WeightLoadScratch &scratch) {
  return load_nvfp4_lora_group_impl<2>(dev, stream, base_keys, in_features,
                                       out_features, b_modes, loras, scratch);
}

Nvfp4LoraGroup<4>
load_nvfp4_lora_group4(DeviceId dev, cudaStream_t stream,
                       const std::array<std::string, 4> &base_keys,
                       int in_features, const std::array<int, 4> &out_features,
                       const std::array<gpu::Nvfp4LinearMode, 4> &b_modes,
                       const LoraIndex *loras, WeightLoadScratch &scratch) {
  return load_nvfp4_lora_group_impl<4>(dev, stream, base_keys, in_features,
                                       out_features, b_modes, loras, scratch);
}

Fp8LinearWeight load_fp8_linear(DeviceId dev, cudaStream_t stream,
                                const SafeTensorsFile &st,
                                const std::string &base_key,
                                WeightLoadScratch &scratch) {
  const std::string wkey = base_key + ".weight";
  const std::string skey = base_key + ".weight_scale";
  const TensorMeta &tm = st.meta(wkey);
  if (tm.dtype != TensorDType::F8_E4M3 || tm.shape.size() != 2) {
    throw std::runtime_error("Expected 2D F8_E4M3 weight for " + wkey);
  }
  const auto span = st.data(wkey);
  Fp8LinearWeight out;
  out.weight = gpu::DeviceBuffer<std::uint8_t>(dev, span.size());
  upload_via_pinned(dev, stream, out.weight.data(), span.data(), span.size(),
                    scratch);
  out.scale = st.has(skey) ? st.read_scalar_f32(skey) : 1.0F;
  return out;
}

} // namespace mdit::models

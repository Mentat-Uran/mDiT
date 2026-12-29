import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { ActiveJobInfo, MditClient, RecipeEntry, StreamCallbacks } from "../client";
import { useGeneration } from "../hooks/useGeneration";
import { I18nProvider } from "../i18n";

const MOCK_RECIPE: RecipeEntry = {
  id: "krea2/t2i",
  family: "krea2",
  label: "Krea 2 T2I",
  description: "mock",
  active: true,
  loaded: true,
  residency: "dit_resident",
  residency_options: ["dit_resident"],
  model_schema: [],
  request_schema: [],
  default_load: { recipe: "krea2/t2i", residency: "dit_resident", models: {} },
  default_params: { prompt: "hi", width: 1024, height: 1024, steps: 4 },
  startup_load_ms: 100,
  active_models: {},
  pipeline: { nodes: [], edges: [] },
};

function Harness({
  client,
  activeServerJob,
  onGenerated,
  pushToast,
}: {
  client: MditClient;
  activeServerJob: ActiveJobInfo | null;
  onGenerated: (filename?: string) => Promise<void>;
  pushToast: (kind: "info" | "success" | "error", text: string) => void;
}) {
  const gen = useGeneration({
    client,
    backendUrl: "http://127.0.0.1:8080",
    connectionState: "online",
    activeServerJob,
    selectedRecipe: MOCK_RECIPE,
    isSelectedLoaded: true,
    currentParams: { prompt: "cat", width: 1024, height: 1024, steps: 4 },
    batchCount: 1,
    batchSize: 1,
    onGenerated,
    pushToast,
  });

  return (
    <button type="button" onClick={() => void gen.generate()}>
      {gen.isGenerating ? "generating" : "idle"}
    </button>
  );
}

describe("useGeneration toast & re-attach guards", () => {
  beforeEach(() => {
    localStorage.clear();
  });

  it("does not re-attach or spam completion toasts when activeServerJob is still stale on result", async () => {
    let resolveGenerate!: (val: { result: any; cancelled: boolean }) => void;
    let capturedCallbacks: StreamCallbacks = {};

    const attachGenerateStream = vi.fn().mockImplementation(async (reqId: string, cbs: StreamCallbacks) => {
      cbs.onAccepted?.(reqId, { recipe: "krea2/t2i", attached: true, finished: true });
      return {
        result: {
          request_id: reqId,
          recipe: "krea2/t2i",
          width: 1024,
          height: 1024,
          seed: 1,
          mime_type: "image/png",
          image_bytes: 123,
          filename: "out.png",
          timings: { total_ms: 1500 },
        },
        cancelled: false,
      };
    });

    const generateStream = vi.fn().mockImplementation((_req: unknown, cbs: StreamCallbacks) => {
      capturedCallbacks = cbs;
      return new Promise((resolve) => {
        resolveGenerate = resolve;
      });
    });

    const client = {
      generateStream,
      attachGenerateStream,
      cancelRequest: vi.fn(),
      cancelAll: vi.fn(),
    } as unknown as MditClient;

    const pushToast = vi.fn();
    let resolveOnGenerated!: () => void;
    const onGenerated = vi.fn().mockImplementation(
      () =>
        new Promise<void>((resolve) => {
          resolveOnGenerated = resolve;
        }),
    );

    const staleJob: ActiveJobInfo = {
      request_id: "req_single_1",
      recipe: "krea2/t2i",
      stage: "denoise",
      started_at_ms: Date.now(),
      batch_count: 1,
      batch_size: 1,
      progress: null,
      attached_clients: 1,
    };

    const { rerender } = render(
      <I18nProvider initialLocale="en">
        <Harness
          client={client}
          activeServerJob={null}
          onGenerated={onGenerated}
          pushToast={pushToast}
        />
      </I18nProvider>,
    );

    fireEvent.click(screen.getByRole("button"));
    expect(generateStream).toHaveBeenCalledTimes(1);

    act(() => {
      capturedCallbacks.onAccepted?.("req_single_1", {
        recipe: "krea2/t2i",
        started_at_ms: Date.now(),
      });
    });

    // Server broadcasts active_job while running; this stays stale briefly when result arrives.
    rerender(
      <I18nProvider initialLocale="en">
        <Harness
          client={client}
          activeServerJob={staleJob}
          onGenerated={onGenerated}
          pushToast={pushToast}
        />
      </I18nProvider>,
    );

    // Result arrives BEFORE server_info clears activeServerJob!
    await act(async () => {
      resolveGenerate({
        result: {
          request_id: "req_single_1",
          recipe: "krea2/t2i",
          width: 1024,
          height: 1024,
          seed: 1,
          mime_type: "image/png",
          image_bytes: 123,
          filename: "out.png",
          timings: { total_ms: 1500 },
        },
        cancelled: false,
      });
      await Promise.resolve();
    });

    // Simulate multiple re-renders while onGenerated is still awaiting listOutputs and activeServerJob is stale.
    rerender(
      <I18nProvider initialLocale="en">
        <Harness
          client={client}
          activeServerJob={staleJob}
          onGenerated={async () => {
            await onGenerated();
          }}
          pushToast={pushToast}
        />
      </I18nProvider>,
    );

    await act(async () => {
      resolveOnGenerated();
      await Promise.resolve();
    });

    await waitFor(() => {
      expect(pushToast).toHaveBeenCalledTimes(1);
    });
    expect(pushToast).toHaveBeenCalledWith("success", expect.stringContaining("1024"));
    expect(attachGenerateStream).not.toHaveBeenCalled();
  });

  it("suppresses resumed toast when attaching to an already-finished job after reload", async () => {
    localStorage.setItem(
      "mdit_active_generation_v1",
      JSON.stringify({
        requestId: "req_already_done",
        recipe: "krea2/t2i",
        startedAtMs: Date.now() - 5000,
        backendUrl: "http://127.0.0.1:8080",
      }),
    );

    const attachGenerateStream = vi.fn().mockImplementation(async (reqId: string, cbs: StreamCallbacks) => {
      cbs.onAccepted?.(reqId, { recipe: "krea2/t2i", attached: true, finished: true });
      return {
        result: {
          request_id: reqId,
          recipe: "krea2/t2i",
          width: 1024,
          height: 1024,
          seed: 2,
          mime_type: "image/png",
          image_bytes: 123,
          filename: "done.png",
          timings: { total_ms: 2100 },
        },
        cancelled: false,
      };
    });

    const client = {
      generateStream: vi.fn(),
      attachGenerateStream,
      cancelRequest: vi.fn(),
      cancelAll: vi.fn(),
    } as unknown as MditClient;

    const pushToast = vi.fn();
    const onGenerated = vi.fn().mockResolvedValue(undefined);

    render(
      <I18nProvider initialLocale="en">
        <Harness
          client={client}
          activeServerJob={null}
          onGenerated={onGenerated}
          pushToast={pushToast}
        />
      </I18nProvider>,
    );

    await waitFor(() => {
      expect(pushToast).toHaveBeenCalledTimes(1);
    });
    expect(attachGenerateStream).toHaveBeenCalledTimes(1);
    expect(pushToast).toHaveBeenCalledWith("success", expect.stringContaining("1024"));
    expect(localStorage.getItem("mdit_active_generation_v1")).toBeNull();
  });
});

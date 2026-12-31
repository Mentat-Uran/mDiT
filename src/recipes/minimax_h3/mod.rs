pub mod r2v;
pub mod t2v;

use crate::recipes::RecipeRegistry;

pub fn register(registry: &mut RecipeRegistry) {
    registry.register(Box::new(t2v::MiniMaxH3T2VRegistered));
    registry.register(Box::new(r2v::MiniMaxH3R2VRegistered));
}

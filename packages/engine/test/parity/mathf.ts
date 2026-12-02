// AssemblyScript's scalar math, as the engine uses it (Mathf.exp, sin, cos, log, pow), for the op-by-op
// parity check (scripts/ops.ts). Built by scripts/ops.ts to build/mathf.wasm.

export function buffer(count: i32): usize {
  return heap.alloc(<usize>count << 2);
}

export function apply(op: i32, p: usize, count: i32): void {
  for (let i = 0; i < count; i++) {
    const at = p + (<usize>i << 2);
    const x = load<f32>(at);
    let y: f32 = 0;
    if (op == 0) y = Mathf.exp(x);
    else if (op == 1) y = Mathf.sin(x);
    else if (op == 2) y = Mathf.cos(x);
    else if (op == 3) y = Mathf.log(x);
    else if (op == 4) y = Mathf.sqrt(x);
    store<f32>(at, y);
  }
}

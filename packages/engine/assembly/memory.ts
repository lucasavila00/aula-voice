// Memory: one bump region. The weights and the fixed tables come first and stay. Above them is the
// work area: each model call starts it again from `workBase`. Memory grows only when a call needs more
// than any call before it, so it is set by the longest input and then used again.
//
// The engine uses no AssemblyScript objects (no classes, arrays or strings): only raw pointers.

let top: usize = (__heap_base + 15) & ~15;
let workBase: usize = 0;

/** `bytes` of memory, 16-byte aligned. */
export function take(bytes: usize): usize {
  const at = top;
  top = (top + bytes + 15) & ~15;
  const pages = <i32>((top + 0xffff) >>> 16);
  const have = memory.size();
  if (pages > have && memory.grow(pages - have) < 0) unreachable();
  return at;
}

/** Floats of memory, set to zero. */
export function floats(count: i32): usize {
  const at = take(<usize>count << 2);
  memory.fill(at, 0, <usize>count << 2);
  return at;
}

/** Floats of memory, not cleared (the caller writes all of them). */
export function scratch(count: i32): usize {
  return take(<usize>count << 2);
}

/** Ends the fixed part: every model call starts its work area here. */
export function fix(): void {
  workBase = top;
}

/** Starts a model call: the work area is empty again. */
export function restart(): void {
  top = workBase;
}

// @ts-ignore: decorator
@inline export function f(p: usize, i: i32): f32 {
  return load<f32>(p + (<usize>i << 2));
}

// @ts-ignore: decorator
@inline export function setf(p: usize, i: i32, v: f32): void {
  store<f32>(p + (<usize>i << 2), v);
}

// @ts-ignore: decorator
@inline export function n(p: usize, i: i32): i32 {
  return load<i32>(p + (<usize>i << 2));
}

// @ts-ignore: decorator
@inline export function setn(p: usize, i: i32, v: i32): void {
  store<i32>(p + (<usize>i << 2), v);
}

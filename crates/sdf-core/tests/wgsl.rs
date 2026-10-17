//! Phase 0 shader-toolchain gate.
//!
//! There are no real renderer shaders yet; this validates that the pinned naga
//! version parses and validates WGSL, so Phase 1 does not discover a toolchain
//! problem after the teacher is written.

#[test]
fn placeholder_wgsl_parses_and_validates() {
    let src = include_str!("../shaders/placeholder.wgsl");
    let module = naga::front::wgsl::parse_str(src).expect("placeholder WGSL parses");
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .expect("placeholder WGSL validates");
}

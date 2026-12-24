use ptx_parser::parse_module_checked;

#[test]
fn explicit_lod_requires_the_level_operand() {
    let ptx = ".version 5.0
        .target sm_35
        .address_size 64
        .global .texref image;
        .entry sample() {
            .reg .f32 x, y, z, lod, r, g, b, a;
            tex.level.3d.v4.f32.f32 {r,g,b,a}, [image,{x,y,z,z}], lod;
            ret;
        }";
    parse_module_checked(ptx).unwrap();
    assert!(parse_module_checked(&ptx.replace("], lod;", "];")).is_err());
    assert!(parse_module_checked(&ptx.replace("tex.level.", "tex.")).is_err());
}

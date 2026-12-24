use ptx_parser::parse_module_checked;

#[test]
fn legacy_uniform_load_and_forward_declaration() {
    let source = ".version 2.1
        .target sm_20
        .visible .func helper()
        .entry run(.param .u64 address) {
            .reg .u64 p;
            .reg .u32 x;
            ld.param.u64 p, [address];
            ldu.global.u32 x, [p];
            ret;
        }
        .visible .func helper() { ret; }";
    let module = parse_module_checked(source).unwrap();
    assert_eq!(module.address_size, usize::BITS as u8);
    assert_eq!(module.directives.len(), 3);
    let explicit = source.replace(".target sm_20", ".target sm_20\n.address_size 32");
    assert_eq!(parse_module_checked(&explicit).unwrap().address_size, 32);
}

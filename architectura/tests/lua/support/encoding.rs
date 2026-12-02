// Valid Lua 5.4 arithmetic companions for synthetic execution fixtures.
pub fn companion(code: architectura::lua::flua::Code, source: i64, operand: i64) -> u32 {
    use architectura::lua::flua::{Code, Version};
    let (mm, event, flip) = match code {
        Code::Add => (Code::Mmbin, 6, 0),
        Code::Sub => (Code::Mmbin, 7, 0),
        Code::Mul => (Code::Mmbin, 8, 0),
        Code::Mod => (Code::Mmbin, 9, 0),
        Code::Pow => (Code::Mmbin, 10, 0),
        Code::Div => (Code::Mmbin, 11, 0),
        Code::Idiv => (Code::Mmbin, 12, 0),
        Code::Band => (Code::Mmbin, 13, 0),
        Code::Bor => (Code::Mmbin, 14, 0),
        Code::Bxor => (Code::Mmbin, 15, 0),
        Code::Shl => (Code::Mmbin, 16, 0),
        Code::Shr => (Code::Mmbin, 17, 0),
        Code::Addk => (Code::Mmbink, 6, 0),
        Code::Subk => (Code::Mmbink, 7, 0),
        Code::Mulk => (Code::Mmbink, 8, 0),
        Code::Modk => (Code::Mmbink, 9, 0),
        Code::Powk => (Code::Mmbink, 10, 0),
        Code::Divk => (Code::Mmbink, 11, 0),
        Code::Idivk => (Code::Mmbink, 12, 0),
        Code::Bandk => (Code::Mmbink, 13, 0),
        Code::Bork => (Code::Mmbink, 14, 0),
        Code::Bxork => (Code::Mmbink, 15, 0),
        Code::Addi => (Code::Mmbini, 6, 0),
        Code::Shri => (Code::Mmbini, 17, 0),
        Code::Shli => (Code::Mmbini, 16, 1),
        _ => panic!("no arithmetic companion for {code:?}"),
    };
    super::word(Version::Lua54, mm, &[source, operand, event, flip])
}

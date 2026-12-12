//! Synthetic programs shared by all three visitors and the Rust interpreter.
use super::{Block, Edge, End::*, Graph, Inst::*};

#[derive(Clone)]
pub struct Program {
    pub blocks: Vec<Block>,
    pub successor: Option<Block>,
}
impl Program {
    pub fn graph(&self) -> Graph<'_> {
        Graph {
            prefix: &self.blocks,
            discovered: self.successor.as_ref(),
        }
    }
}

pub fn diamond() -> Program {
    Program {
        blocks: vec![
            Block {
                code: vec![Const(128), Less(0, 3)],
                end: If(4, Edge(1, [0, 1, 2]), Edge(2, [0, 1, 2])),
            },
            Block {
                code: vec![
                    Div(0, 1),
                    Const(1),
                    And(0, 4),
                    Const(165),
                    Const(90),
                    Store(5, 6),
                    Store(2, 7),
                ],
                end: Jump(Edge(3, [3, 1, 2])),
            },
            Block {
                code: vec![Shift(0)],
                end: Jump(Edge(3, [3, 1, 2])),
            },
            Block {
                code: vec![Const(1), Xor(1, 3), Choice(7)],
                end: If(4, Edge(4, [0, 1, 2]), Edge(5, [0, 5, 2])),
            },
            Block {
                code: vec![],
                end: Return(0, [0, 1, 2]),
            },
        ],
        successor: Some(Block {
            code: vec![Load(2), Add(0, 3)],
            end: Return(1, [4, 1, 2]),
        }),
    }
}

pub fn swaps() -> Program {
    Program {
        blocks: vec![
            Block {
                code: vec![
                    Const(1),
                    Add(2, 3),
                    Const(3),
                    Less(4, 5),
                    Choice(8),
                    Xor(7, 7),
                    Add(0, 8),
                ],
                end: If(6, Edge(0, [1, 9, 4]), Edge(1, [1, 9, 4])),
            },
            Block {
                code: vec![],
                end: Return(0, [0, 1, 2]),
            },
        ],
        successor: None,
    }
}

pub fn chain(dense: bool) -> Program {
    let mut code = vec![Add(0, 1)];
    for i in 3..99 {
        code.push(Add(i, 1));
    }
    Program {
        blocks: vec![Block {
            code,
            end: Return(0, [if dense { 99 } else { 3 }, 1, 2]),
        }],
        successor: None,
    }
}

pub fn cases() -> Vec<(&'static str, Program, Program)> {
    let base = diamond();
    let mut open = base.clone();
    open.successor = None;
    let mut cases = vec![
        ("identity", base.clone(), base.clone()),
        ("open", open.clone(), open.clone()),
        ("partial", open, base.clone()),
    ];
    for (name, p) in [
        ("sparse", chain(false)),
        ("dense", chain(true)),
        ("swaps", swaps()),
    ] {
        cases.push((name, p.clone(), p));
    }
    for (name, id, op) in [
        ("domain", 1, PartialDiv(0, 1)),
        ("wide_shift", 2, TruncatedShift(0)),
        ("unsupported", 2, Call),
    ] {
        let mut changed = base.clone();
        changed.blocks[id].code[0] = op;
        cases.push((name, base.clone(), changed));
    }
    let mut reversed = base.clone();
    reversed.blocks[1].code.swap(5, 6);
    cases.push(("alias", base.clone(), reversed));
    let mut wrong = base.clone();
    wrong.successor.as_mut().unwrap().end = Return(2, [4, 1, 2]);
    cases.push(("destination", base, wrong));
    for (name, selected) in [("selected", true), ("unselected", false)] {
        let mut left = chain(false);
        left.blocks[0] = Block {
            code: vec![
                PartialDiv(0, 2),
                Const(u8::from(selected)),
                Select {
                    cond: 4,
                    yes: 3,
                    no: 0,
                    strict: false,
                },
            ],
            end: Return(0, [5, 1, 2]),
        };
        let mut right = left.clone();
        right.blocks[0].code[2] = Select {
            cond: 4,
            yes: 3,
            no: 0,
            strict: true,
        };
        cases.push((name, left, right));
    }
    cases
}

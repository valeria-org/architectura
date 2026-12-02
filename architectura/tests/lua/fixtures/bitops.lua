local function compute(a, b)
    return ~a, a & b, a | b, a ~ b, a << b, a >> b
end
return compute(7, 2)

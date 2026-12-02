local seed = 7
local text = "a string constant"
local template = {1, 2, 3, label = text, enabled = true}
local function compute(a, ...)
    local total = seed + a
    for i = 1, 4 do total = total + i end
    for key, value in pairs(template) do
        if type(value) == "number" then total = total + value end
    end
    local function nested(b) return total * b, text, false, nil end
    return nested(...)
end
return compute(2, 3)

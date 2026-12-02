local function forward(...)
  collect()
  return ...
end
local first, second, third = ...
collect(first)
if first then return forward(first, second, third) end
return forward(produce())

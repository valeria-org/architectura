local function inner(left, right)
  local answer = left + right
  return answer
end
local function outer(left, right)
  local answer = inner(left, right)
  return answer
end
local answer = outer(...)
return answer

local check, head = ...
local function dive(node)
  check(node)
  if node == nil then return true end
  local value = dive(node.next)
  return value
end
return dive(head)

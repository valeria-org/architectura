local observe, head = ...

local function dive(node)
  if node == nil then return observe(node) end
  local first, second, third = dive(node.next)
  return first, second, third
end

return dive(head)

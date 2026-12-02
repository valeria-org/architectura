local function target(state)
  local captured = state.initial
  state.saved = function(value)
    if value ~= nil then captured = value end
    return captured
  end
  state.entered = true
  error(state, 0)
end
local function handler(state)
  state.observed = state.saved()
  state.saved(false)
  probe(state)
  if state.retry and not state.retried then
    state.retried = true
    error(state, 0)
  end
  return state.replacement, state
end
local state = ...
return xpcall(function() return target(state) end, handler)

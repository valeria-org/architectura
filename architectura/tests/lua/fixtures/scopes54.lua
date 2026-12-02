local which = ...
local mt
local function closer(t, cause)
  t.closed = true
  observe(t, cause)
  if t.id == "B" and which == "replace_next" then
    mt.__close=function(t, cause) t.closed=true;observe(t,cause,"alternate") end
  end
  if t.id == "B" then
    if which == "b_error" or which == "both_errors" or which == "block_error" or which == "handler_errors" or which == "handler_chain" then
      throw({id="B"})
    elseif which == "close_nil" then throw(nil)
    elseif which == "close_false" then throw(false)
    end
  elseif t.id == "A" and (which == "a_error" or which == "both_errors" or which == "handler_errors" or which == "handler_chain") then
    throw({id="A"})
  end
end
mt = {__close=closer}
if which == "body_error_gc" then mt.__gc=function(t) observe_finalized(t) end end
if which == "callable" then
  mt.__close=attach({}, {__call=function(_,t,cause) t.closed=true;observe(t,cause,"callable") end})
end
local function make(id) return attach({id=id}, mt) end
local function body()
  local a <close> = make("A")
  if which == "nil_false" then
    local ignored_nil <close> = nil
    local ignored_false <close> = false
  elseif which == "block" or which == "block_error" then
    do local b <close> = make("B") end
  elseif which == "goto" then
    do local b <close> = make("B"); goto after end
    ::after::
  elseif which == "break" then
    while true do local b <close> = make("B"); break end
  elseif which == "iterator" then
    local once = false
    local function iter()
      if once then return nil end
      once = true
      return "item"
    end
    for value in iter, nil, nil, make("I") do observe_item(value) end
  else
    local b <close> = make("B")
    if which == "body_error" or which == "body_error_gc" or which == "handler" or which == "handler_errors" or which == "handler_chain" then throw({id="body"})
    elseif which == "body_nil" then throw(nil)
    elseif which == "body_false" then throw(false)
    elseif which == "late_replace" then
      mt.__close = function(t, cause) t.closed=true; observe(t, cause, "alternate") end
    elseif which == "return_open" then return produce()
    elseif which == "return_closed" then return a, nil, b
    end
  end
  return {id="R"}, nil, 7
end
if which == "handler" or which == "handler_errors" or which == "handler_chain" then
  return protect(body, function(cause) observe_handler(cause); return {id="handled"} end)
end
return body()

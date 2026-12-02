local which = ...
local weak = attach({}, {__mode = 'v'})
local mt = {}
local function final(t)
  record('fin', t.id)
  if which == 'gc_error' and t.id == 'B' then throw('gc_B') end
end
local function close(t, cause)
  collect()
  record('close', t.id, cause, weak[1] ~= nil, weak[2] ~= nil, weak[3] ~= nil)
  if t.id == 'B' then
    if which == 'new' or which == 'new_collect' then
      attach({id='C'}, {__gc=final})
      if which == 'new_collect' then collect() end
    elseif which == 'replace' then
      mt.__close = function(v, err) collect();record('other', v.id, err) end
    elseif which == 'nested' then
      local n <close> = attach({id='N'}, {__close=function(v, err)
        collect();record('nested', v.id, err);throw('nested_error')
      end})
    elseif which == 'nil_B' then throw(nil)
    elseif which == 'false_B' then throw(false)
    elseif which == 'error_B' then throw('error_B')
    elseif which == 'both' then throw({id='error_B'}) end
  elseif which == 'both' then throw({id='error_A'})
  elseif which == 'new_on_A' then attach({id='C'}, {__gc=final}) end
end
mt.__close = close
if which == 'callable' then
  mt.__close = attach({}, {__call=function(_,t,err) return close(t,err) end})
end
if which == 'gc' or which == 'gc_error' then mt.__gc = final end
local a, spacer, b = attach({id='A'},mt), {id='spacer'}, attach({id='B'},mt)
weak[1], weak[2], weak[3] = a, spacer, b
return a, spacer, b

local which, left, right = ...
if which == 'call_local' then local target=left; return target()
elseif which == 'call_global' then return absent_global()
elseif which == 'call_field' then return left.missing()
elseif which == 'call_method' then return left:missing()
elseif which == 'call_index' then return left[2]()
elseif which == 'call_upvalue' then local function f() return left() end; return f()
elseif which == 'index' then return left.field
elseif which == 'newindex' then left.field=right
elseif which == 'key' then left[right]=true
elseif which == 'len' then return #left
elseif which == 'arith' then return left+right
elseif which == 'arith_const' then return left+1
elseif which == 'arith_flip' then return 1+left
elseif which == 'unm' then return -left
elseif which == 'bit' then return left&right
elseif which == 'bit_const' then return left&1
elseif which == 'bnot' then return ~left
elseif which == 'compare' then return left<right
elseif which == 'concat' then return left..right
elseif which == 'div_zero' then return left//right
elseif which == 'mod_zero' then return left%right
elseif which == 'for_initial' then for i=left,2 do end
elseif which == 'for_limit' then for i=1,left do end
elseif which == 'for_step' then for i=1,2,left do end
elseif which == 'close_bad' then local resource <close> = left; return true
elseif which == 'close_method' then local resource <close> = attach({}, {__close=false}); return true
elseif which == 'close_unwind' then
  local outer <close> = attach({}, {__close=false})
  local inner <close> = attach({}, {__close=function() local zero=0;return 1//zero end})
  return true
elseif which == 'meta_call' then return attach({}, {__add=false})+1
elseif which == 'index_redirect' then return attach({}, {__index=false}).field
elseif which == 'newindex_redirect' then attach({}, {__newindex=false}).field=1
elseif which == 'index_loop' then local mt={};mt.__index=mt;attach(mt,mt);return attach({},mt).field
elseif which == 'newindex_loop' then local mt={};mt.__newindex=mt;attach(mt,mt);attach({},mt).field=1
elseif which == 'scoped_error' then
  local resource <close> = attach({}, {__close=function(_,err) observe(err) end})
  return #left
elseif which == 'for_close_bad' then
  local function gen() return nil end
  for _ in gen,nil,nil,left do end
elseif which == 'for_iterator' then for _ in left do end
elseif which == 'call_constant' then return ('literal')()
elseif which == 'call_flow' then return (left or absent_global)()
end

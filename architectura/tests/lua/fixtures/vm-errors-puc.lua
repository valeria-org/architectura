local which, left, right = ...
if which == 'call_local' then local target=left;return target()
elseif which == 'call_global' then return absent_global()
elseif which == 'call_field' then return left.missing()
elseif which == 'call_method' then return left:missing()
elseif which == 'call_index' then return left[2]()
elseif which == 'call_upvalue' then local function f() return left() end;return f()
elseif which == 'call_constant' then return ('literal')()
elseif which == 'call_flow' then return (left or absent_global)()
elseif which == 'index' then return left.field
elseif which == 'newindex' then left.field=right
elseif which == 'key' then left[right]=true
elseif which == 'len' then return #left
elseif which == 'arith' then return left+right
elseif which == 'arith_const' then return left+1
elseif which == 'arith_flip' then return 1+left
elseif which == 'upvalue_arith' then local function f() return left+right end;return f()
elseif which == 'unm' then return -left
elseif which == 'compare' then return left<right
elseif which == 'concat' then return left..right
elseif which == 'for_initial' then for i=left,2 do end
elseif which == 'for_limit' then for i=1,left do end
elseif which == 'for_step' then for i=1,2,left do end
elseif which == 'for_multi' then for i=left,right,false do end
elseif which == 'for_iterator' then for _ in left do end
elseif which == 'meta_call' then return attach({}, {__add=false})+1
elseif which == 'meta_unm' then return -attach({}, {__unm=false})
elseif which == 'meta_len' then return #attach({}, {__len=false})
elseif which == 'index_redirect' then return attach({}, {__index=false}).field
elseif which == 'newindex_redirect' then attach({}, {__newindex=false}).field=1
elseif which == 'index_loop' then local mt={};mt.__index=mt;attach(mt,mt);return attach({},mt).field
elseif which == 'newindex_loop' then local mt={};mt.__newindex=mt;attach(mt,mt);attach({},mt).field=1
-- Lua 5.3-only syntax is inserted here by generate_vm_errors_puc.py.
end

local total = false
local mt = {__gc = function(t)
  total = t.n
  checkpoint(t, total)
end}
do
  local a = attach({n=1}, mt)
  local b = attach({n=10}, mt)
end
collect()
collect()
return total

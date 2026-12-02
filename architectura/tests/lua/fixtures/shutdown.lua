local captured = "compiled capture"
local mt = {__gc = function(t)
  checkpoint(t.id, captured)
end}
attach({id="A"}, mt)
attach({id="B"}, mt)
return true

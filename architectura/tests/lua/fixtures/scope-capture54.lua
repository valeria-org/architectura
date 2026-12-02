local x = 1
local getter = function() return x end
local resource <close> = attach({}, {__close=function()
  x = 9
  observe_capture()
end})
return x, getter

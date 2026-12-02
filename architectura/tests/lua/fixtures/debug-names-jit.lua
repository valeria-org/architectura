local seed = 7
return function(pause, ...)
  local total = seed
  pause("entry")
  for i = 1, 2 do
    pause("numeric")
    total = total + i
  end
  for key, value in ipairs({2, 3}) do
    pause("generic")
    total = total + value
  end
  do
    local temporary = total
    pause("nested")
    total = temporary
  end
  local function capture() return total, seed end
  pause("capture")
  return capture
end

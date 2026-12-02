local function outer(seed)
  local total = seed
  for i = 1, 3 do total = total + i end
  for k, v in ipairs({2, 3}) do total = total + v end
  do local short = total; total = short end
  local function get() return total end
  return get, total
end
return outer(0)

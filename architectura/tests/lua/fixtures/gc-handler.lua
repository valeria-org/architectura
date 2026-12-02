local function handler(thrown)
  local replacement = thrown.replacement
  thrown = nil
  collect()
  return replacement
end
return xpcall(function() throw_new() end, handler)

local function discard(key)
  key = nil
  collect()
end
local weak = weak_table()
discard(install(weak))
collect()
return weak

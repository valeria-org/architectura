local weak = weak_table()
do
  local key = {}
  local value = {back=key}
  weak[key] = value
  local unused1, unused2 = {}, {}
end
collect()
return weak

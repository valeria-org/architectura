local weak = weak_table()
do
  local key = {}
  weak[key] = {back=key}
end
collect()
flip()
collect()
return weak

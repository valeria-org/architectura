local function mutate(target, value, thrown)
  target.saved = value
  error(thrown, 0)
end
return mutate(...)

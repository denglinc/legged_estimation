-- Points a link to another page of the site at its HTML: page.md and page.md#anchor become page.html and
-- page.html#anchor. Links with a scheme (https:, mailto:) are left as they are.
function Link(el)
  if not el.target:match("^%a[%w+.-]*:") then
    el.target = el.target:gsub("%.md$", ".html"):gsub("%.md#", ".html#")
  end
  return el
end

// Typeset only the formulas marked by pymdownx.arithmatex and their copies in
// the table of contents. MathJax typesets once on page load, which is enough
// while navigation.instant is off.
window.MathJax = {
  options: { ignoreHtmlClass: ".*|", processHtmlClass: "arithmatex|md-ellipsis" },
};

export function renderMarkdown(element, source) {
  if (!window.marked || !window.DOMPurify) {
    element.textContent = source;
    return;
  }

  const html = window.marked.parse(source, { gfm: true, breaks: true });
  element.replaceChildren();
  const template = document.createElement("template");
  template.innerHTML = window.DOMPurify.sanitize(html);
  element.append(template.content);

  if (window.renderMathInElement) {
    window.renderMathInElement(element, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false },
        { left: "\\(", right: "\\)", display: false },
        { left: "\\[", right: "\\]", display: true },
      ],
      throwOnError: false,
    });
  }

  element.querySelectorAll("a").forEach((link) => {
    link.target = "_blank";
    link.rel = "noopener noreferrer";
  });
}

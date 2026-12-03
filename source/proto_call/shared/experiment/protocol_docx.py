"""Fill the existing template, including placeholders split across Word runs."""
import re
from io import BytesIO
from xml.dom import minidom
from zipfile import ZipFile

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
FIELD = re.compile(r"{{([a-z_]+)}}")


def paragraphs(document):
    for paragraph in document.getElementsByTagNameNS(W, "p"):
        nodes = paragraph.getElementsByTagNameNS(W, "t")
        strings = ["".join(child.data for child in node.childNodes if child.nodeType == child.TEXT_NODE)
                   for node in nodes]
        yield nodes, strings


def template_outline(template):
    with ZipFile(template) as archive:
        doc = minidom.parseString(archive.read("word/document.xml"))
    lines = ["".join(strings).strip() for _, strings in paragraphs(doc)]
    outline = "\n".join(line for line in lines if line)
    return outline, list(dict.fromkeys(FIELD.findall(outline)))


def render(template, values):
    output = BytesIO()
    with ZipFile(template) as source, ZipFile(output, "w") as target:
        for part in source.infolist():
            content = source.read(part)
            if part.filename == "word/document.xml":
                doc = minidom.parseString(content)
                for nodes, strings in paragraphs(doc):
                    original = "".join(strings)
                    matches = list(FIELD.finditer(original))
                    if not matches:
                        continue
                    offsets = []
                    for index, value in enumerate(strings):
                        offsets.extend((index, pos) for pos in range(len(value)))
                    for match in reversed(matches):
                        i, start = offsets[match.start()]
                        j, end = offsets[match.end() - 1]
                        tail = strings[j][end + 1:]
                        strings[i] = strings[i][:start] + values.get(match[1], "—") + tail
                        for idx in range(i + 1, j + 1):
                            strings[idx] = ""
                    for node, value in zip(nodes, strings):
                        while node.firstChild:
                            node.removeChild(node.firstChild)
                        lines = value.split("\n")
                        node.appendChild(doc.createTextNode(lines[0]))
                        node.setAttribute("xml:space", "preserve")
                        sibling = node.nextSibling
                        for line in lines[1:]:
                            node.parentNode.insertBefore(doc.createElementNS(W, "w:br"), sibling)
                            extra = node.cloneNode(False)
                            extra.appendChild(doc.createTextNode(line))
                            node.parentNode.insertBefore(extra, sibling)
                content = doc.toxml(encoding="UTF-8")
            target.writestr(part, content)
    return output.getvalue()

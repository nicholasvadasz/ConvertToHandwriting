"""Fingerprint the layout inputs while ignoring normal paint-only changes."""

from copy import deepcopy
import os

from lxml import etree
import tinycss2

from pengpt_preview import cache_key


SVG = "{http://www.w3.org/2000/svg}"
SODIPODI = "{http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd}"
PAINT = {
    "color", "fill", "fill-opacity", "fill-rule", "stroke", "stroke-opacity",
    "stroke-width", "stroke-dasharray", "stroke-dashoffset", "stroke-linecap",
    "stroke-linejoin", "stroke-miterlimit", "opacity", "paint-order", "filter",
    "clip-path", "mask", "mix-blend-mode", "text-decoration",
    "text-decoration-line", "text-decoration-style", "text-decoration-color",
    "text-decoration-thickness",
}


def without_paint(css):
    declarations = tinycss2.parse_declaration_list(css, skip_comments=True, skip_whitespace=True)
    if any(item.type == "error" for item in declarations):
        return css
    return tinycss2.serialize([item for item in declarations
                               if item.type != "declaration" or item.lower_name not in PAINT])


def layout_key(document, source_ids):
    root = deepcopy(document.getroot())
    for view in root.findall(SODIPODI + "namedview"):
        root.remove(view)
    root.attrib.pop(SODIPODI + "docname", None)
    sheets = list(root.iter(SVG + "style"))
    # Attribute selectors could use a paint attribute to choose a font or layout.
    if not any("[" in (sheet.text or "") or "attr(" in (sheet.text or "").lower() for sheet in sheets):
        selected = set(source_ids)
        text_nodes = set()
        for text in root.iter(SVG + "text"):
            if text.get("id") in selected:
                text_nodes.update(text.iter())
                text_nodes.update(text.iterancestors())
        for element in text_nodes:
            for name in list(element.attrib):
                if name in PAINT:
                    del element.attrib[name]
            inline = element.get("style")
            if inline is not None:
                remaining = without_paint(inline)
                if remaining:
                    element.set("style", remaining)
                else:
                    element.attrib.pop("style")
        for sheet in sheets:
            rules = tinycss2.parse_stylesheet(sheet.text or "", skip_comments=True, skip_whitespace=True)
            if any(rule.type == "error" for rule in rules):
                continue
            for rule in rules:
                if rule.type == "qualified-rule":
                    body = without_paint(tinycss2.serialize(rule.content))
                    rule.content = tinycss2.parse_component_value_list(body)
            sheet.text = tinycss2.serialize(rules)
    try:
        snapshot = etree.tostring(root, method="c14n", with_comments=False)
    except etree.C14NError:
        return None
    return cache_key("layout", "fixed-stroke-v2", source_ids, os.getenv("DOCUMENT_PATH"),
                     os.getenv("INKSCAPE_COMMAND"), snapshot)

import json
from typing import Any, Dict, List, Optional

import requests
from bs4 import BeautifulSoup
from bs4.element import Tag


class BaseScraper:
    """Base class for provider scrapers.

    Subclasses must implement scrape_all_model_data().
    """

    def __init__(self, url: str) -> None:
        self.url = url
        self.session = requests.Session()

    def scrape_all_model_data(self) -> List[Dict[str, Any]]:
        raise NotImplementedError("Subclasses must implement this method")

    def _fetch_page(self) -> str:
        resp = self.session.get(self.url)
        print(f"Fetching {self.url} - Status code: {resp.status_code}")
        if resp.status_code != 200:
            raise RuntimeError(f"Failed to load page: {self.url} (status={resp.status_code})")
        return resp.text

    def _save_json(self, payload: Dict[str, Any], filename: str) -> None:
        with open(filename, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=4, ensure_ascii=False)


class GoogleGeminiScraper(BaseScraper):
    """Scraper for Google's Gemini pricing page.

    Public method:
        scrape_all_model_data() -> List[Dict]
    """

    def __init__(self, url: str = "https://ai.google.dev/gemini-api/docs/pricing") -> None:
        super().__init__(url=url)

    def scrape_all_model_data(self) -> List[Dict[str, Any]]:
        html = self._fetch_page()
        soup = BeautifulSoup(html, "html.parser")

        model_sections = soup.find_all("div", class_="models-section")
        models_data: List[Dict[str, Any]] = []

        for section in model_sections:
            model_name = self._get_model_name(section)
            if not model_name:
                continue

            model_code = self._get_model_code(section)
            variants, additional_tables = self._parse_model_pricing_block(section)

            if variants or additional_tables:
                entry: Dict[str, Any] = {
                    "model_name": model_name,
                    "model_code": model_code,
                    "variants": variants,
                }
                if additional_tables:
                    entry["additional_tables"] = additional_tables
                models_data.append(entry)

        # persist locally
        self._save_json({"models": models_data}, "models_pricing.json")
        return models_data

    def _get_model_name(self, section: BeautifulSoup) -> str:
        tag = section.find("h2")
        return tag.get_text(strip=True) if tag else ""

    def _get_model_code(self, section: BeautifulSoup) -> str:
        tag = section.find("em")
        return tag.get_text(strip=True) if tag else ""

    def _unique_variant_key(self, variants: Dict[str, List[Dict[str, str]]], base: str) -> str:
        """Ensure JSON object keys are unique when labels repeat or are missing."""
        key = (base or "").strip().lower() or "variant"
        if key not in variants:
            return key
        n = 2
        while f"{key}_{n}" in variants:
            n += 1
        return f"{key}_{n}"

    def _variant_label_from_table(self, table: Tag) -> str:
        cap = table.find("caption")
        if cap:
            t = cap.get_text(strip=True)
            if t:
                return t.lower()
        for attr in ("aria-label", "data-label", "title"):
            v = table.get(attr)
            if v and str(v).strip():
                return str(v).strip().lower()
        return ""

    def _variant_label_between_section_and_table(self, section: Tag, table: Tag) -> str:
        for sib in section.next_siblings:
            if not isinstance(sib, Tag):
                continue
            if sib is table:
                break
            if (
                sib.name == "table"
                and "pricing-table" in (sib.get("class") or [])
            ):
                break
            if sib.name in ("h3", "h4", "h5", "h6"):
                t = sib.get_text(strip=True)
                if t:
                    return t.lower()
        return ""

    def _variant_key_for_tab(self, tab: Tag, table: Tag) -> str:
        h3 = tab.find("h3")
        if h3:
            t = h3.get_text(strip=True)
            if t:
                return t.lower()
        return self._variant_label_from_table(table)

    def _variant_key_standalone(self, section: Tag, table: Tag) -> str:
        label = self._variant_label_from_table(table)
        if label:
            return label
        label = self._variant_label_between_section_and_table(section, table)
        if label:
            return label
        return ""

    def _tag_siblings_until_next_model(self, section: Tag) -> List[Tag]:
        """Direct siblings of the model block until the next `div.models-section`."""
        out: List[Tag] = []
        for sib in section.next_siblings:
            if not isinstance(sib, Tag):
                continue
            if sib.name == "div" and "models-section" in (sib.get("class") or []):
                break
            out.append(sib)
        return out

    def _collect_pricing_tables_from_siblings(self, siblings: List[Tag]) -> List[tuple[Tag, Tag]]:
        """
        Top-level pricing tables after a model: either `table.pricing-table` or
        `div.devsite-table-wrapper` wrapping that table.

        Returns (table, heading_anchor): use heading_anchor's previous siblings to find
        h2/h3 before the block (wrapper counts when the table is nested).
        """
        out: List[tuple[Tag, Tag]] = []
        for s in siblings:
            if s.name == "table" and "pricing-table" in (s.get("class") or []):
                out.append((s, s))
                continue
            if s.name != "div":
                continue
            cls = s.get("class") or []
            if "devsite-table-wrapper" in cls or "table-wrapper" in cls:
                t = s.find("table", class_="pricing-table")
                if t:
                    out.append((t, s))
        return out

    def _nearest_heading_before_block(self, anchor: Tag) -> str:
        cur: Any = anchor.previous_sibling
        while cur:
            if isinstance(cur, Tag):
                if cur.name in ("h2", "h3", "h4"):
                    return cur.get_text(strip=True)
                if cur.name == "table" and "pricing-table" in (cur.get("class") or []):
                    break
                if cur.name == "div" and "models-section" in (cur.get("class") or []):
                    break
            cur = cur.previous_sibling
        return ""

    def _wrap_supplemental_table(self, table: Tag, heading_anchor: Tag) -> Dict[str, Any]:
        heading = self._nearest_heading_before_block(heading_anchor)
        out: Dict[str, Any] = {"rows": self._parse_table_rows(table)}
        if heading:
            out["heading"] = heading
        return out

    def _parse_model_pricing_block(
        self, section: BeautifulSoup
    ) -> tuple[Dict[str, List[Dict[str, str]]], List[Dict[str, Any]]]:
        """
        Main tier variants (tabs or first standalone table), plus any further
        `pricing-table` blocks before the next model (e.g. tools pricing).
        """
        variants: Dict[str, List[Dict[str, str]]] = {}
        additional: List[Dict[str, Any]] = []

        if not isinstance(section, Tag):
            return variants, additional

        siblings = self._tag_siblings_until_next_model(section)
        tabs = next(
            (s for s in siblings if s.name == "div" and "ds-selector-tabs" in (s.get("class") or [])),
            None,
        )
        top_tables = self._collect_pricing_tables_from_siblings(siblings)

        if tabs:
            for tab in tabs.find_all("section"):
                table = tab.find("table", class_="pricing-table")
                if not table:
                    continue
                raw = self._variant_key_for_tab(tab, table)
                variant_name = self._unique_variant_key(variants, raw)
                variants[variant_name] = self._parse_table_rows(table)
            for tbl, anchor in top_tables:
                additional.append(self._wrap_supplemental_table(tbl, anchor))
        elif top_tables:
            first_tbl, first_anchor = top_tables[0]
            raw = self._variant_key_standalone(section, first_tbl)
            variant_name = self._unique_variant_key(variants, raw)
            variants[variant_name] = self._parse_table_rows(first_tbl)
            for tbl, anchor in top_tables[1:]:
                additional.append(self._wrap_supplemental_table(tbl, anchor))

        return variants, additional

    @staticmethod
    def _cell_text(cell: Tag) -> str:
        return cell.get_text(separator="\n", strip=True)

    def _unique_header_labels(self, raw: List[str]) -> List[str]:
        """Make header keys JSON-friendly and unique if the page repeats labels."""
        seen: Dict[str, int] = {}
        out: List[str] = []
        for i, h in enumerate(raw):
            base = (h or "").strip() or f"column_{i}"
            n = seen.get(base, 0) + 1
            seen[base] = n
            out.append(base if n == 1 else f"{base}_{n}")
        return out

    def _header_cells_from_thead(self, table: Tag) -> List[Tag]:
        thead = table.find("thead")
        if not thead:
            return []
        tr = thead.find("tr")
        if not tr:
            return []
        return tr.find_all(["th", "td"], recursive=False)

    def _split_header_and_body_rows(self, table: Tag) -> tuple[List[str], List[Tag]]:
        """
        Headers from thead, or first tbody row if it only uses <th>.
        Remaining <tr> elements are data rows.
        """
        header_cells = self._header_cells_from_thead(table)
        tbody = table.find("tbody")
        body_container: Optional[Tag] = tbody if tbody else table

        if not body_container:
            return self._unique_header_labels([]), []

        all_rows = body_container.find_all("tr", recursive=False)
        if not header_cells and all_rows:
            first = all_rows[0]
            th_only = first.find_all("th", recursive=False)
            td_any = first.find_all("td", recursive=False)
            if th_only and not td_any:
                header_cells = th_only
                all_rows = all_rows[1:]

        labels = self._unique_header_labels([self._cell_text(c) for c in header_cells])
        return labels, all_rows

    def _parse_table_rows(self, table: BeautifulSoup) -> List[Dict[str, str]]:
        """Map each row to column headers from the table (any number of columns)."""
        if not isinstance(table, Tag):
            return []

        headers, data_rows = self._split_header_and_body_rows(table)
        rows_out: List[Dict[str, str]] = []

        for tr in data_rows:
            cells = tr.find_all(["td", "th"], recursive=False)
            if not cells:
                continue
            values = [self._cell_text(c) for c in cells]

            if not headers:
                headers = self._unique_header_labels([f"column_{i}" for i in range(len(values))])

            row: Dict[str, str] = {}
            for i, name in enumerate(headers):
                row[name] = values[i] if i < len(values) else ""
            for i in range(len(headers), len(values)):
                row[f"column_{i}"] = values[i]
            rows_out.append(row)

        return rows_out


if __name__ == "__main__":
    # Example usage for Google Gemini
    scraper = GoogleGeminiScraper()
    models = scraper.scrape_all_model_data()
    print(f"Scraped {len(models)} models. JSON written to 'models_pricing.json'")

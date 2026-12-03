#!/usr/bin/env python3
"""arXiv API helper: query by id_list or search_query. Prints TSV."""
import sys, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET

NS = {'a': 'http://www.w3.org/2005/Atom'}


def fetch(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=45) as r:
                return r.read().decode('utf-8', 'replace')
        except Exception as e:  # noqa
            print(f"# retry {i} {e}", file=sys.stderr)
            time.sleep(3 * (i + 1))
    return None


def parse(xml, show_abs=False):
    root = ET.fromstring(xml)
    out = []
    for e in root.findall('a:entry', NS):
        aid = e.find('a:id', NS).text.split('/abs/')[-1]
        ti = ' '.join(e.find('a:title', NS).text.split())
        pub = e.find('a:published', NS).text[:10]
        upd = e.find('a:updated', NS).text[:10]
        au = [x.find('a:name', NS).text for x in e.findall('a:author', NS)]
        ab = ' '.join((e.find('a:summary', NS).text or '').split())
        cat = e.find('arxiv:primary_category', {'arxiv': 'http://arxiv.org/schemas/atom'})
        lines = [aid, pub, upd, ti, ', '.join(au[:3]) + (' et al.' if len(au) > 3 else ''), f"n_auth={len(au)}", cat.get('term') if cat is not None else '']
        if show_abs:
            lines.append(ab)
        out.append('\t'.join(lines))
    return out


if __name__ == '__main__':
    mode = sys.argv[1]
    val = sys.argv[2]
    n = sys.argv[3] if len(sys.argv) > 3 else '40'
    if mode == 'id':
        url = f"https://export.arxiv.org/api/query?id_list={val}&max_results={n}"
    else:
        url = f"https://export.arxiv.org/api/query?search_query={urllib.parse.quote(val)}&start=0&max_results={n}&sortBy=relevance"
    x = fetch(url)
    if x:
        print(f"# QUERY: {mode} {val}")
        for l in parse(x): print(l)

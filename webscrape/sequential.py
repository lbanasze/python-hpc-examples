from bs4 import BeautifulSoup as soup
import json
import re
import requests
import time
import xml.etree.ElementTree as ET

def get_page(target_url):
    resp = requests.get(target_url)
    if resp.status_code != 200:
        print(f"Received status code {resp.status_code} from target url {target_url}.")
        return ""
    
    return resp.text

def process_xml(xml, namespaces, parent_match_condition, children_match_conditions):
    """Parses XML information up to 2 levels deep

    Args:
        xml (str): The xml string to parse
        namespaces (dict): Relevant xml namespaces
        parent_match_condition (str): Condition to match for parent selection
        children_match_conditions (dict[str]): Conditions to select children from the parent
    """
    tree = ET.ElementTree(ET.fromstring(xml))
    root = tree.getroot()
    parents = root.findall(parent_match_condition, namespaces=namespaces)
    
    articles = []
    for parent in parents:
        new_article = {}
        for key, child_match_condition in children_match_conditions.items():
            matches = parent.findall(child_match_condition, namespaces=namespaces)

            if len(matches) >= 1:
                new_article[key] = ', '.join([match.text for match in matches])

        if new_article:
            articles.append(new_article)
    
    return articles

def process_html(html):
    scraper = soup(html, 'html.parser')

    title = ""
    title_elements = scraper.find_all(class_=re.compile(r'-title'))
    if title_elements:
        title = title_elements[0].get_text().strip()

    subtitle = ""
    subtitle_elements = scraper.find_all(class_=re.compile(r'-subtitle'))
    if subtitle_elements:
        subtitle = subtitle_elements[0].get_text().strip()

    return title, subtitle

def main():
    # Get all of the pages for fwp mt
    target_url = "https://fwp.mt.gov/sitemap.xml"
    namespaces = {
        "ns": "http://www.sitemaps.org/schemas/sitemap/0.9"
    }
    parent_match_condition = ".//ns:url"
    children_match_conditions = {
        "url": ".//ns:loc"
    }

    xml = get_page(target_url)
    urls = process_xml(xml, namespaces, parent_match_condition, children_match_conditions)

    pages = []
    title_count = 0
    start = time.time()
    for url in urls:
        html = get_page(url['url'])
        title = ""
        subtitle = ""
        if html:
            title, subtitle = process_html(html)
            if title or subtitle:
                title_count += 1

        pages.append({"url": url['url'], "title": title, "subtitle": subtitle})

    print(f"Page processing took {time.time() - start} seconds.")
    print(f"Found {len(pages)} pages for target url {target_url}. Found titles/subtitles for {title_count}/{len(pages)}.")
            
    outfile_name = "fwp_mt_pages.json"
    with open(outfile_name, "w") as outfile:
        json.dump(pages, outfile) 
        print(f"Wrote {len(pages)} pages for target url {target_url} to {outfile_name}.")


if __name__ == "__main__":
    main()
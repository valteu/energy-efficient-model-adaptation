#!/bin/bash
"exec" "poetry" "run" "python3" "$0"

from os import listdir
from os.path import isfile, join
import re

def get_folders(path):
    """gives a list of all paths to folders to a directory (path)"""
    return [join(path, p) for p in listdir(path) if not isfile(p)]

def get_md_files(path):
    """gives a list of all markdown file names in a directory (path)"""
    return [p for p in listdir(path) if ".md" in p]

def get_md_file_title(filepath):
    """gives the first #1 heading of a markdown file"""
    with open(filepath, encoding="utf-8") as file:
        for line in file.readlines():
            if re.match("(?m)^#(?!#)(.*)", line):
                return line[2:-1]
            
def write_content_after(path, add_content, after):
    """writes content after line containing string in start_after"""
    with open(path, encoding="utf-8") as file:
        content = file.read()
    if not after in content: 
        return
    content_lines = content.split("\n")
    start_after_index = min([i for i, line in enumerate(content_lines) if after in line])
    content_before = "\n".join(content_lines[:start_after_index+1])

    with open(path, "w", encoding="utf-8") as file:
        file.write(f"{content_before}\n")
        file.write(add_content)

def get_markdown_list(items):
    """write a list of items containing title and link to a other file in a markdown readable list"""
    content = ""
    for heading, filename in items:
        content += f"- [{heading}]({filename})\n"
    return content

if __name__ == "__main__":
    DOC_FOLDER = "./docs"

    docu_dirs = get_folders(DOC_FOLDER)
    overview = {}
    for doc_dir in docu_dirs:
        doc_name = doc_dir.split("/")[-1]
        docu_files = get_md_files(doc_dir)
        docu_files.remove("README.md")
        headers = [get_md_file_title(f"{doc_dir}/{file}") for file in docu_files]
        content = get_markdown_list(zip(headers, docu_files))
        write_content_after(f"{doc_dir}/README.md", content, after="## Available")
        overview[f"### **{doc_name.capitalize()}**"] = get_markdown_list(zip(headers, [f"{doc_name}/{file}" for file in docu_files]))
    
    content = "\n"
    for header, lst in overview.items():
        content += f"{header}\n{lst}\n"
    write_content_after(f"{DOC_FOLDER}/README.md", content, after="## **Documentation Overview**")

    print("Success writing documentation README.md files")
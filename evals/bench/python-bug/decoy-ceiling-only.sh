#!/bin/bash
# Rounds the page count up properly but leaves end_index claiming "21-30 of 25" on the last page.
sed -i 's|    return count // per_page|    return -(-count // per_page)|' catalog/paging.py

import scrapy
from scrapy.crawler import CrawlerProcess
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
from urllib.parse import urljoin
import re

class TextScraper(scrapy.Spider):
    name = 'text_scraper'
    
    # English sources
    english_sources = [
        'https://www.bbc.com/news',
        'https://www.reuters.com/',
        'https://www.theguardian.com/international',
        'https://www.nytimes.com/',
        'https://www.washingtonpost.com/',
        'https://www.economist.com/',
        'https://www.nature.com/',
        'https://www.sciencedaily.com/',
        'https://www.techcrunch.com/',
        'https://www.bbc.com/learningenglish'
    ]
    
    # Greeklish sources (Greek news sites and forums)
    greeklish_sources = [
        'https://www.tovima.gr/',
        'https://www.iefimerida.gr/',
        'https://www.protothema.gr/',
        'https://www.news247.gr/',
        'https://www.newsbomb.gr/',
        'https://www.newsit.gr/',
        'https://www.newsbeast.gr/',
        'https://www.newsroom.gr/',
        'https://www.news.gr/',
        'https://www.newsbomb.gr/'
    ]
    
    def __init__(self, *args, **kwargs):
        super(TextScraper, self).__init__(*args, **kwargs)
        self.english_texts = []
        self.greeklish_texts = []
        self.english_count = 0
        self.greeklish_count = 0
        self.last_display = 0
        
    def start_requests(self):
        # Start with English sources
        for url in self.english_sources:
            yield scrapy.Request(url=url, callback=self.parse_english, meta={'source': 'english'})
        
        # Start with Greeklish sources
        for url in self.greeklish_sources:
            yield scrapy.Request(url=url, callback=self.parse_greeklish, meta={'source': 'greeklish'})
    
    def parse_english(self, response):
        """Parse English content"""
        # Extract text from paragraphs
        paragraphs = response.css('p::text').getall()
        
        # Clean and filter paragraphs
        for text in paragraphs:
            text = text.strip()
            if len(text.split()) >= 5 and len(text.split()) <= 50:  # Filter by length
                if self.is_english(text):
                    self.english_texts.append(text)
                    self.english_count += 1
                    
                    # Display progress every 100 texts
                    if self.english_count - self.last_display >= 100:
                        self.display_progress()
                        self.last_display = self.english_count
    
    def parse_greeklish(self, response):
        """Parse Greeklish content"""
        # Extract text from paragraphs
        paragraphs = response.css('p::text').getall()
        
        # Clean and filter paragraphs
        for text in paragraphs:
            text = text.strip()
            if len(text.split()) >= 5 and len(text.split()) <= 50:  # Filter by length
                if self.is_greeklish(text):
                    self.greeklish_texts.append(text)
                    self.greeklish_count += 1
                    
                    # Display progress every 100 texts
                    if self.greeklish_count - self.last_display >= 100:
                        self.display_progress()
                        self.last_display = self.greeklish_count
    
    def is_english(self, text):
        """Check if text is English"""
        # Basic English word patterns
        english_patterns = [
            r'\b(the|a|an|and|or|but|in|on|at|to|for|of|with|by)\b',
            r'\b(is|are|was|were|have|has|had|do|does|did)\b',
            r'\b(he|she|it|they|we|you|I|me|him|her|them|us)\b'
        ]
        
        # Check if text contains English patterns
        return any(re.search(pattern, text.lower()) for pattern in english_patterns)
    
    def is_greeklish(self, text):
        """Check if text is Greeklish"""
        # Common Greeklish patterns
        greeklish_patterns = [
            r'\b(einai|eimai|eisai|einai|thelo|theleis|thelei)\b',
            r'\b(kala|kakos|kalos|omorfos|asximos)\b',
            r'\b(efxaristo|parakalo|kalimera|kalispera|kalinichta)\b',
            r'\b(pos|ti|pou|pote|giati|pws)\b'
        ]
        
        # Check if text contains Greeklish patterns
        return any(re.search(pattern, text.lower()) for pattern in greeklish_patterns)
    
    def display_progress(self):
        """Display current progress"""
        print("\nCurrent Progress:")
        print(f"English texts collected: {self.english_count}")
        print(f"Greeklish texts collected: {self.greeklish_count}")
        
        if self.english_count > 0:
            print("\nSample English texts:")
            for text in random.sample(self.english_texts[-5:], min(5, len(self.english_texts))):
                print(f"- {text}")
        
        if self.greeklish_count > 0:
            print("\nSample Greeklish texts:")
            for text in random.sample(self.greeklish_texts[-5:], min(5, len(self.greeklish_texts))):
                print(f"- {text}")
    
    def closed(self, reason):
        """Called when spider is closed"""
        # Create DataFrame
        df = pd.DataFrame({
            'text': self.english_texts + self.greeklish_texts,
            'label': ['english'] * len(self.english_texts) + ['greeklish'] * len(self.greeklish_texts)
        })
        
        # Save to CSV
        df.to_csv('data/scraped_texts.csv', index=False)
        
        print("\nFinal Results:")
        print(f"Total English texts collected: {self.english_count}")
        print(f"Total Greeklish texts collected: {self.greeklish_count}")
        print("\nData saved to 'data/scraped_texts.csv'")

def main():
    # Create data directory if it doesn't exist
    import os
    os.makedirs('data', exist_ok=True)
    
    # Run the scraper
    process = CrawlerProcess({
        'USER_AGENT': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'ROBOTSTXT_OBEY': True,
        'DOWNLOAD_DELAY': 2,  # Add delay between requests
        'CONCURRENT_REQUESTS': 1,  # Limit concurrent requests
        'LOG_LEVEL': 'INFO'
    })
    
    process.crawl(TextScraper)
    process.start()

if __name__ == "__main__":
    main() 
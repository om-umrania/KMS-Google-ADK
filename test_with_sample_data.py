"""
Test Script for KMS-Google-ADK with 30 Sample Notes
Demonstrates the system working with real sample data.
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Any

# Import our tools
from tools.local_note_tool import LocalNoteTool
from tools.simple_entity_tool import SimpleEntityTool
from tools.vector_search_tool import VectorSearchTool
from tools.graph_update_tool import GraphUpdateTool
from tools.working_prediction_tool import WorkingPredictionTool


class SampleDataTester:
    """Test the KMS system with 30 sample markdown files."""
    
    def __init__(self, sample_notes_dir: str = "sample_notes"):
        """Initialize the tester with sample data directory."""
        self.sample_notes_dir = Path(sample_notes_dir)
        
        # Initialize tools
        self.note_tool = LocalNoteTool("notes")
        self.entity_tool = SimpleEntityTool()
        self.vector_tool = VectorSearchTool()
        self.graph_tool = GraphUpdateTool()
        self.prediction_tool = WorkingPredictionTool()
        
        print("✅ KMS-Google-ADK Sample Data Tester initialized!")
        print(f"📁 Sample notes directory: {self.sample_notes_dir}")
    
    def load_sample_notes(self) -> List[Dict[str, Any]]:
        """Load all sample notes from the sample_notes directory."""
        sample_notes = []
        
        if not self.sample_notes_dir.exists():
            print(f"❌ Sample notes directory not found: {self.sample_notes_dir}")
            return []
        
        # Get all markdown files
        md_files = list(self.sample_notes_dir.glob("*.md"))
        print(f"📚 Found {len(md_files)} sample markdown files")
        
        for md_file in md_files:
            try:
                # Read the markdown file
                content = md_file.read_text(encoding='utf-8')
                
                # Parse frontmatter (simple parsing)
                if content.startswith('---'):
                    parts = content.split('---', 2)
                    if len(parts) >= 3:
                        frontmatter_text = parts[1].strip()
                        body = parts[2].strip()
                        
                        # Simple YAML parsing (basic)
                        frontmatter = {}
                        for line in frontmatter_text.split('\n'):
                            if ':' in line:
                                key, value = line.split(':', 1)
                                key = key.strip()
                                value = value.strip().strip('"\'')
                                frontmatter[key] = value
                    else:
                        frontmatter = {}
                        body = content
                else:
                    frontmatter = {}
                    body = content
                
                # Extract title from frontmatter or filename
                title = frontmatter.get('title', md_file.stem.replace('-', ' ').title())
                
                # Extract tags
                tags = []
                if 'tags' in frontmatter:
                    tags_str = frontmatter['tags'].strip('[]')
                    tags = [tag.strip().strip('"\'') for tag in tags_str.split(',')]
                
                sample_notes.append({
                    'filename': md_file.name,
                    'title': title,
                    'content': body,
                    'frontmatter': frontmatter,
                    'tags': tags
                })
                
            except Exception as e:
                print(f"⚠️  Error reading {md_file.name}: {e}")
                continue
        
        print(f"✅ Successfully loaded {len(sample_notes)} sample notes")
        return sample_notes
    
    def process_sample_notes(self, sample_notes: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Process all sample notes through the KMS system."""
        print("\n🔄 Processing sample notes through KMS system...")
        
        results = {
            'processed': 0,
            'errors': 0,
            'entities_found': 0,
            'embeddings_created': 0,
            'graph_nodes_created': 0,
            'notes': []
        }
        
        for i, note in enumerate(sample_notes, 1):
            print(f"\n📝 Processing note {i}/{len(sample_notes)}: {note['title']}")
            
            try:
                # Create note in local storage
                note_path = f"sample_{note['filename']}"
                result = self.note_tool.create_or_update(
                    path=note_path,
                    frontmatter_data=note['frontmatter'],
                    body=note['content']
                )
                
                if result['status'] == 'error':
                    print(f"   ❌ Error creating note: {result.get('error', 'Unknown error')}")
                    results['errors'] += 1
                    continue
                
                note_id = result['note_id']
                results['processed'] += 1
                
                # Extract entities
                print("   🔍 Extracting entities...")
                entities = self.entity_tool.extract_entities(note['content'])
                entity_count = len(entities['entities']) + len(entities['keyphrases'])
                results['entities_found'] += entity_count
                print(f"   ✅ Found {entity_count} entities and keyphrases")
                
                # Create simple embedding
                embedding = self._create_simple_embedding(note['content'])
                
                # Store in vector database
                print("   💾 Storing in vector database...")
                self.vector_tool.upsert_embedding(
                    note_id=note_id,
                    path=result['path'],
                    title=note['title'],
                    content=note['content'],
                    embedding=embedding,
                    metadata={'tags': note['tags'], 'source': 'sample_data'}
                )
                results['embeddings_created'] += 1
                
                # Update graph
                print("   🕸️  Updating knowledge graph...")
                self.graph_tool.upsert_node(
                    node_id=note_id,
                    node_type="note",
                    title=note['title'],
                    path=result['path'],
                    metadata={'tags': note['tags'], 'source': 'sample_data'}
                )
                results['graph_nodes_created'] += 1
                
                # Store note info
                results['notes'].append({
                    'note_id': note_id,
                    'title': note['title'],
                    'tags': note['tags'],
                    'entity_count': entity_count,
                    'path': result['path']
                })
                
                print(f"   ✅ Successfully processed: {note['title']}")
                
            except Exception as e:
                print(f"   ❌ Error processing note: {e}")
                results['errors'] += 1
                continue
        
        return results
    
    def test_search_functionality(self, sample_notes: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Test search functionality with various queries."""
        print("\n🔍 Testing search functionality...")
        
        # Test queries based on sample data
        test_queries = [
            "machine learning",
            "docker containers",
            "web development",
            "database design",
            "security best practices",
            "cloud computing",
            "python programming",
            "react components",
            "kubernetes orchestration",
            "devops practices"
        ]
        
        search_results = {}
        
        for query in test_queries:
            print(f"\n🔍 Testing query: '{query}'")
            
            # Plan the query
            plan = self.prediction_tool.plan_query(query)
            print(f"   📋 Query plan: {plan.query_type} using {plan.strategy}")
            
            # Create query embedding
            query_embedding = self._create_simple_embedding(query)
            
            # Search vector database
            results = self.vector_tool.search(query_embedding, k=5, filters=plan.filters)
            
            if not results:
                # Fallback to text search
                results = self.vector_tool.search_by_text(query, k=5, filters=plan.filters)
            
            # Rerank results
            reranked = self.prediction_tool.rerank_candidates(results, query)
            
            search_results[query] = {
                'plan': plan,
                'results_count': len(reranked),
                'top_results': reranked[:3]  # Top 3 results
            }
            
            print(f"   ✅ Found {len(reranked)} results")
            
            # Show top results
            for i, result in enumerate(reranked[:3], 1):
                title = getattr(result, 'title', 'Unknown')
                score = getattr(result, 'rerank_score', 0)
                print(f"      {i}. {title} (score: {score:.3f})")
        
        return search_results
    
    def generate_summary_report(self, processing_results: Dict[str, Any], search_results: Dict[str, Any]) -> str:
        """Generate a comprehensive summary report."""
        report = []
        report.append("=" * 60)
        report.append("KMS-GOOGLE-ADK SAMPLE DATA TEST REPORT")
        report.append("=" * 60)
        
        # Processing Summary
        report.append("\n📊 PROCESSING SUMMARY")
        report.append("-" * 30)
        report.append(f"Total sample notes: {len(processing_results['notes'])}")
        report.append(f"Successfully processed: {processing_results['processed']}")
        report.append(f"Errors encountered: {processing_results['errors']}")
        report.append(f"Entities extracted: {processing_results['entities_found']}")
        report.append(f"Embeddings created: {processing_results['embeddings_created']}")
        report.append(f"Graph nodes created: {processing_results['graph_nodes_created']}")
        
        # Sample Notes Summary
        report.append("\n📚 SAMPLE NOTES SUMMARY")
        report.append("-" * 30)
        for note in processing_results['notes']:
            report.append(f"• {note['title']} ({note['entity_count']} entities, tags: {', '.join(note['tags'][:3])})")
        
        # Search Results Summary
        report.append("\n🔍 SEARCH TESTING SUMMARY")
        report.append("-" * 30)
        for query, results in search_results.items():
            report.append(f"• '{query}': {results['results_count']} results found")
        
        # Graph Statistics
        graph_stats = self.graph_tool.get_graph_stats()
        report.append("\n🕸️  KNOWLEDGE GRAPH STATISTICS")
        report.append("-" * 30)
        report.append(f"Total nodes: {graph_stats.get('node_count', 0)}")
        report.append(f"Total edges: {graph_stats.get('edge_count', 0)}")
        report.append(f"Average connections: {graph_stats.get('avg_connections', 0):.2f}")
        
        # System Health
        report.append("\n✅ SYSTEM HEALTH")
        report.append("-" * 30)
        success_rate = (processing_results['processed'] / len(processing_results['notes'])) * 100
        report.append(f"Processing success rate: {success_rate:.1f}%")
        report.append(f"Search functionality: {'Working' if search_results else 'Not tested'}")
        report.append(f"Knowledge graph: {'Populated' if graph_stats.get('node_count', 0) > 0 else 'Empty'}")
        
        # Recommendations
        report.append("\n💡 RECOMMENDATIONS")
        report.append("-" * 30)
        if processing_results['errors'] > 0:
            report.append("• Review error logs to identify processing issues")
        if graph_stats.get('edge_count', 0) == 0:
            report.append("• Implement linking agent to create graph relationships")
        if success_rate < 100:
            report.append("• Improve error handling and validation")
        report.append("• Consider implementing real embedding models for better semantic search")
        report.append("• Add more sophisticated entity extraction")
        report.append("• Implement bi-directional linking between related notes")
        
        report.append("\n" + "=" * 60)
        report.append("END OF REPORT")
        report.append("=" * 60)
        
        return "\n".join(report)
    
    def _create_simple_embedding(self, text: str) -> List[float]:
        """Create a simple embedding for text (placeholder implementation)."""
        # Simple hash-based embedding (not semantic, but works for demo)
        words = text.lower().split()
        embedding = [0.0] * 10  # 10-dimensional embedding
        
        for i, word in enumerate(words[:10]):  # Use first 10 words
            # Simple hash-based value
            hash_val = hash(word) % 1000 / 1000.0
            embedding[i] = hash_val
        
        return embedding
    
    def run_full_test(self):
        """Run the complete test suite."""
        print("🚀 Starting KMS-Google-ADK Sample Data Test")
        print("=" * 50)
        
        # Load sample notes
        sample_notes = self.load_sample_notes()
        if not sample_notes:
            print("❌ No sample notes found. Exiting.")
            return
        
        # Process sample notes
        processing_results = self.process_sample_notes(sample_notes)
        
        # Test search functionality
        search_results = self.test_search_functionality(sample_notes)
        
        # Generate and display report
        report = self.generate_summary_report(processing_results, search_results)
        print("\n" + report)
        
        # Save report to file
        report_file = "sample_data_test_report.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"\n📄 Detailed report saved to: {report_file}")
        print("\n✅ Sample data test completed successfully!")


def main():
    """Main function to run the sample data test."""
    tester = SampleDataTester()
    tester.run_full_test()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Comprehensive benchmark for vocabulary-constrained Chinese generation with semantic evaluation."""

import time
import json
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Set, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import jieba

from approaches.guidance_regex_approach import GuidanceRegexApproach
from approaches.outlines_approach import OutlinesApproach
from approaches.logits_approach import LogitsApproach


# Standardized model for all approaches
STANDARD_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CRITIC_MODEL = "Qwen/Qwen2.5-3B-Instruct"  # Larger model for critique


class SemanticCritic:
    """Evaluates generated text for semantic coherence and flow."""
    
    def __init__(self, model_name: str = CRITIC_MODEL):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        
    def load_model(self):
        """Load the critic model."""
        print(f"Loading critic model: {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
    def evaluate(self, text: str, vocabulary: Set[str], prompt: str) -> Dict:
        """Evaluate generated text for semantic coherence and flow."""
        if self.model is None:
            self.load_model()
            
        # Create evaluation prompt
        eval_prompt = f"""请评估以下中文文本的质量：

原始提示：{prompt}
生成的文本：{text}

请从以下几个方面评分（1-5分）：
1. 语义连贯性：句子之间是否有逻辑联系
2. 语法正确性：语法是否正确
3. 故事完整性：是否形成了完整的故事
4. 词汇使用：词汇使用是否自然

请用JSON格式回答，例如：
{{"coherence": 4, "grammar": 5, "completeness": 3, "vocabulary": 4, "overall": 4, "comment": "简短评论"}}

评分："""

        inputs = self.tokenizer(eval_prompt, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.3,  # Low temperature for consistent evaluation
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        
        # Parse JSON response
        try:
            # Extract JSON from response - look for complete JSON object
            import re
            # More robust pattern that handles nested braces and quotes
            json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', response)
            if json_match:
                try:
                    scores = json.loads(json_match.group())
                    # Ensure all required fields are present
                    required_fields = ["coherence", "grammar", "completeness", "vocabulary", "overall"]
                    for field in required_fields:
                        if field not in scores:
                            scores[field] = 3  # Default middle score
                    if "comment" not in scores:
                        scores["comment"] = "评估完成"
                except json.JSONDecodeError:
                    # Try to extract individual scores if JSON parsing fails
                    scores = self._extract_scores_fallback(response)
            else:
                scores = self._extract_scores_fallback(response)
        except Exception as e:
            scores = {
                "coherence": 3,
                "grammar": 3,
                "completeness": 3,
                "vocabulary": 3,
                "overall": 3,
                "comment": f"Evaluation error: {str(e)[:50]}"
            }
            
        return scores
    
    def _extract_scores_fallback(self, response: str) -> Dict:
        """Fallback method to extract scores from response."""
        scores = {
            "coherence": 3,
            "grammar": 3,
            "completeness": 3,
            "vocabulary": 3,
            "overall": 3,
            "comment": "Parsed with fallback method"
        }
        
        # Try to find individual scores in the response
        import re
        
        # Look for patterns like "coherence": 4 or coherence: 4
        for key in scores.keys():
            if key == "comment":
                continue
                
            # Try different patterns
            patterns = [
                rf'"{key}"\s*:\s*(\d)',  # "coherence": 4
                rf'{key}\s*:\s*(\d)',      # coherence: 4
                rf'{key}.*?(\d)分',          # coherence：4分
            ]
            
            for pattern in patterns:
                match = re.search(pattern, response, re.IGNORECASE)
                if match:
                    score = int(match.group(1))
                    if 1 <= score <= 5:
                        scores[key] = score
                    break
        
        return scores


class VocabularyManager:
    """Manages HSK vocabulary loading and organization."""
    
    @staticmethod
    def load_hsk_level(level: int) -> Set[str]:
        """Load vocabulary for a specific HSK level."""
        vocab_file = f"data/hsk{level}_vocab.txt"
        vocab = set()
        
        with open(vocab_file, 'r', encoding='utf-8') as f:
            for line in f:
                word = line.strip()
                if word and not word.startswith('﻿'):  # Skip BOM
                    # Clean BOM if present
                    word = word.replace('﻿', '')
                    vocab.add(word)
                    
        return vocab
    
    @staticmethod
    def load_cumulative_hsk(max_level: int) -> Set[str]:
        """Load cumulative vocabulary up to a specific HSK level."""
        cumulative_vocab = set()
        for level in range(1, max_level + 1):
            cumulative_vocab.update(VocabularyManager.load_hsk_level(level))
        return cumulative_vocab


# Global configuration for easier modification
test_prompts = [
    "我是一个学生，每天",
    "我有一个好朋友",
    "今天早上",
    "我的家乡很美",
    "上个星期"
]

hsk_levels = [1, 2, 3, 4, 5, 6]


def run_comprehensive_benchmark():
    """Run comprehensive benchmark across all HSK levels."""
    
    print("="*80)
    print("COMPREHENSIVE VOCABULARY-CONSTRAINED GENERATION BENCHMARK")
    print("="*80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Standard model: {STANDARD_MODEL}")
    print(f"Critic model: {CRITIC_MODEL}")
    print()
    
    # Initialize approaches with standard model
    approaches = [
        ("Guidance Regex", GuidanceRegexApproach(STANDARD_MODEL)),
        ("Outlines", OutlinesApproach(STANDARD_MODEL)),
        ("Logits Processor", LogitsApproach(STANDARD_MODEL))
    ]
    
    # Initialize semantic critic
    critic = SemanticCritic()
    
    # Results storage
    all_results = []
    sample_generations = []
    
    # Test each HSK level
    for hsk_level in hsk_levels:
        print(f"\n{'='*60}")
        print(f"Testing HSK Level {hsk_level}")
        print(f"{'='*60}")
        
        # Load vocabulary
        if hsk_level <= 2:
            vocab = VocabularyManager.load_hsk_level(hsk_level)
        else:
            # Use cumulative vocabulary for higher levels
            vocab = VocabularyManager.load_cumulative_hsk(hsk_level)
            
        print(f"Vocabulary size: {len(vocab)} words")
        
        # Test each prompt
        for prompt_idx, prompt in enumerate(test_prompts):
            print(f"\nPrompt {prompt_idx + 1}: '{prompt}'")
            
            # Test each approach
            for approach_name, approach in approaches:
                print(f"  Testing {approach_name}...", end="", flush=True)
                
                try:
                    # Generate text
                    start_time = time.time()
                    result = approach.generate(
                        prompt=prompt,
                        known_words=vocab,
                        unknown_words=set(),
                        max_length=50  # Standardized length
                    )
                    generation_time = time.time() - start_time
                    
                    # Validate vocabulary compliance
                    text = result.get('text', '')
                    segments = list(jieba.cut(text))
                    violations = []
                    
                    for seg in segments:
                        if seg.strip() and seg not in vocab and seg not in '，。！？、；：""''（）《》【】 \n\t':
                            violations.append(seg)
                    
                    compliance_rate = 1.0 - (len(violations) / len(segments)) if segments else 1.0
                    
                    # Semantic evaluation
                    semantic_scores = critic.evaluate(text, vocab, prompt)
                    
                    # Store results
                    result_entry = {
                        'hsk_level': hsk_level,
                        'vocab_size': len(vocab),
                        'prompt': prompt,
                        'approach': approach_name,
                        'text': text,
                        'text_length': len(text),
                        'generation_time': generation_time,
                        'violations': violations,
                        'violation_count': len(violations),
                        'compliance_rate': compliance_rate,
                        'coherence_score': semantic_scores['coherence'],
                        'grammar_score': semantic_scores['grammar'],
                        'completeness_score': semantic_scores['completeness'],
                        'vocabulary_score': semantic_scores['vocabulary'],
                        'overall_score': semantic_scores['overall'],
                        'critic_comment': semantic_scores['comment']
                    }
                    
                    all_results.append(result_entry)
                    
                    # Store sample generation
                    if prompt_idx == 0:  # First prompt as sample
                        sample_generations.append({
                            'hsk_level': hsk_level,
                            'approach': approach_name,
                            'text': text[:100] + '...' if len(text) > 100 else text,
                            'violations': violations[:3] if violations else [],
                            'overall_score': semantic_scores['overall']
                        })
                    
                    print(f" ✓ (compliance: {compliance_rate:.1%}, score: {semantic_scores['overall']}/5)")
                    
                except Exception as e:
                    print(f" ✗ Error: {str(e)[:50]}")
                    all_results.append({
                        'hsk_level': hsk_level,
                        'vocab_size': len(vocab),
                        'prompt': prompt,
                        'approach': approach_name,
                        'error': str(e)
                    })
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save detailed results
    df_results = pd.DataFrame(all_results)
    df_results.to_csv(f"results/comprehensive_benchmark_{timestamp}.csv", index=False)
    
    # Save sample generations
    df_samples = pd.DataFrame(sample_generations)
    df_samples.to_csv(f"results/sample_generations_{timestamp}.csv", index=False)
    
    # Save summary statistics
    create_summary_report(df_results, timestamp)
    
    # Create visualizations
    create_comprehensive_visualizations(df_results, df_samples, timestamp)
    
    print("\n\nBenchmark completed!")
    print(f"Results saved to: results/comprehensive_benchmark_{timestamp}.csv")
    

def create_summary_report(df: pd.DataFrame, timestamp: str):
    """Create a comprehensive summary report."""
    
    # Filter out error rows
    df_clean = df[~df['approach'].isna()].copy()
    
    summary = {
        'timestamp': timestamp,
        'total_tests': len(df_clean),
        'model': STANDARD_MODEL,
        'approaches': df_clean['approach'].unique().tolist(),
        'hsk_levels_tested': sorted(df_clean['hsk_level'].unique().tolist()),
        
        'overall_statistics': {
            'by_approach': {},
            'by_hsk_level': {}
        },
        
        'best_performers': {
            'compliance': {},
            'semantic_quality': {}
        }
    }
    
    # Statistics by approach
    for approach in df_clean['approach'].unique():
        approach_data = df_clean[df_clean['approach'] == approach]
        summary['overall_statistics']['by_approach'][approach] = {
            'avg_compliance_rate': float(approach_data['compliance_rate'].mean()),
            'avg_generation_time': float(approach_data['generation_time'].mean()),
            'avg_overall_score': float(approach_data['overall_score'].mean()),
            'avg_coherence': float(approach_data['coherence_score'].mean()),
            'total_violations': int(approach_data['violation_count'].sum())
        }
    
    # Statistics by HSK level
    for level in sorted(df_clean['hsk_level'].unique()):
        level_data = df_clean[df_clean['hsk_level'] == level]
        summary['overall_statistics']['by_hsk_level'][f'HSK_{level}'] = {
            'vocab_size': int(level_data['vocab_size'].iloc[0]),
            'avg_compliance_rate': float(level_data['compliance_rate'].mean()),
            'avg_overall_score': float(level_data['overall_score'].mean())
        }
    
    # Best performers
    best_compliance = df_clean.groupby('approach')['compliance_rate'].mean().sort_values(ascending=False)
    summary['best_performers']['compliance'] = best_compliance.to_dict()
    
    best_semantic = df_clean.groupby('approach')['overall_score'].mean().sort_values(ascending=False)
    summary['best_performers']['semantic_quality'] = best_semantic.to_dict()
    
    # Save summary
    with open(f"results/summary_report_{timestamp}.json", 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        

def create_comprehensive_visualizations(df_results: pd.DataFrame, df_samples: pd.DataFrame, timestamp: str):
    """Create comprehensive visualizations."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 16))
    
    # Filter clean data
    df_clean = df_results[~df_results['approach'].isna()].copy()
    
    # 1. Compliance Rate by Approach and HSK Level
    ax1 = plt.subplot(3, 3, 1)
    pivot_compliance = df_clean.pivot_table(
        values='compliance_rate', 
        index='approach', 
        columns='hsk_level', 
        aggfunc='mean'
    )
    sns.heatmap(pivot_compliance, annot=True, fmt='.2f', cmap='RdYlGn', ax=ax1)
    ax1.set_title('Compliance Rate by Approach and HSK Level')
    
    # 2. Semantic Quality Scores
    ax2 = plt.subplot(3, 3, 2)
    quality_metrics = ['coherence_score', 'grammar_score', 'completeness_score', 'vocabulary_score']
    quality_data = df_clean.groupby('approach')[quality_metrics].mean()
    quality_data.plot(kind='bar', ax=ax2)
    ax2.set_title('Semantic Quality Scores by Approach')
    ax2.legend(labels=['Coherence', 'Grammar', 'Completeness', 'Vocabulary'])
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45)
    
    # 3. Generation Time vs Vocabulary Size
    ax3 = plt.subplot(3, 3, 3)
    for approach in df_clean['approach'].unique():
        data = df_clean[df_clean['approach'] == approach]
        avg_times = data.groupby('vocab_size')['generation_time'].mean()
        ax3.plot(avg_times.index, avg_times.values, marker='o', label=approach)
    ax3.set_xlabel('Vocabulary Size')
    ax3.set_ylabel('Generation Time (s)')
    ax3.set_title('Generation Time vs Vocabulary Size')
    ax3.legend()
    
    # 4. Overall Score Distribution
    ax4 = plt.subplot(3, 3, 4)
    df_clean.boxplot(column='overall_score', by='approach', ax=ax4)
    ax4.set_title('Overall Score Distribution by Approach')
    ax4.set_xlabel('Approach')
    ax4.set_ylabel('Overall Score (1-5)')
    
    # 5. Violations by HSK Level
    ax5 = plt.subplot(3, 3, 5)
    violations_by_level = df_clean.groupby(['hsk_level', 'approach'])['violation_count'].mean().unstack()
    violations_by_level.plot(kind='bar', ax=ax5)
    ax5.set_title('Average Violations by HSK Level')
    ax5.set_xlabel('HSK Level')
    ax5.set_ylabel('Average Violations')
    ax5.legend(title='Approach')
    
    # 6. Compliance vs Semantic Quality Scatter
    ax6 = plt.subplot(3, 3, 6)
    for approach in df_clean['approach'].unique():
        data = df_clean[df_clean['approach'] == approach]
        ax6.scatter(data['compliance_rate'], data['overall_score'], 
                   label=approach, alpha=0.6, s=50)
    ax6.set_xlabel('Compliance Rate')
    ax6.set_ylabel('Overall Semantic Score')
    ax6.set_title('Compliance vs Semantic Quality')
    ax6.legend()
    
    # 7. Text Length Distribution
    ax7 = plt.subplot(3, 3, 7)
    df_clean.boxplot(column='text_length', by='approach', ax=ax7)
    ax7.set_title('Generated Text Length by Approach')
    ax7.set_xlabel('Approach')
    ax7.set_ylabel('Text Length (characters)')
    
    # 8. Performance Radar Chart
    ax8 = plt.subplot(3, 3, 8, projection='polar')
    metrics = ['Compliance', 'Coherence', 'Grammar', 'Speed', 'Overall']
    
    for approach in df_clean['approach'].unique():
        approach_data = df_clean[df_clean['approach'] == approach]
        values = [
            approach_data['compliance_rate'].mean(),
            approach_data['coherence_score'].mean() / 5,
            approach_data['grammar_score'].mean() / 5,
            1 - (approach_data['generation_time'].mean() / df_clean['generation_time'].max()),
            approach_data['overall_score'].mean() / 5
        ]
        
        angles = [n / float(len(metrics)) * 2 * 3.14159 for n in range(len(metrics))]
        values += values[:1]  # Complete the circle
        angles += angles[:1]
        
        ax8.plot(angles, values, 'o-', linewidth=2, label=approach)
        ax8.fill(angles, values, alpha=0.25)
    
    ax8.set_xticks(angles[:-1])
    ax8.set_xticklabels(metrics)
    ax8.set_title('Overall Performance Comparison')
    ax8.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    
    # 9. Sample Generations Table
    ax9 = plt.subplot(3, 3, 9)
    ax9.axis('tight')
    ax9.axis('off')
    
    # Create sample text for display
    sample_display = []
    for _, row in df_samples.head(9).iterrows():
        sample_display.append([
            f"HSK {row['hsk_level']}",
            row['approach'],
            row['text'][:40] + '...',
            f"{row['overall_score']}/5"
        ])
    
    table = ax9.table(cellText=sample_display,
                     colLabels=['Level', 'Approach', 'Sample Text', 'Score'],
                     cellLoc='left',
                     loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    ax9.set_title('Sample Generations')
    
    plt.suptitle(f'Comprehensive Vocabulary-Constrained Generation Benchmark\nModel: {STANDARD_MODEL}', 
                 fontsize=16)
    plt.tight_layout()
    plt.savefig(f'results/comprehensive_visualization_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Visualizations saved to: results/comprehensive_visualization_{timestamp}.png")


if __name__ == "__main__":
    # Create results directory if it doesn't exist
    Path("results").mkdir(exist_ok=True)
    
    # Run benchmark
    run_comprehensive_benchmark()
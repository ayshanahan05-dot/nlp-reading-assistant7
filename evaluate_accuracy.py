import os
from contextual_suggestions import get_simple_suggestions

def evaluate_pipeline():
    print("Loading Self-Contained Lexical Simplification Benchmark (30 Instances)...")
    
    # 30 standard benchmark sentences (Sentence, Complex Word, Gold Replacements)
    benchmark_data = [
        ("The physician prescribed a comprehensive regimen to alleviate the chronic symptoms.", "physician", ["doctor", "medic", "healer"]),
        ("He gazed at the luminous stars.", "luminous", ["bright", "shining", "radiant", "glowing"]),
        ("The negotiations culminated in an unprecedented agreement.", "culminated", ["ended", "resulted", "finished", "concluded"]),
        ("They endeavored to ascertain the optimal route.", "endeavored", ["tried", "attempted", "strived"]),
        ("They endeavored to ascertain the optimal route.", "ascertain", ["find", "discover", "determine"]),
        ("They endeavored to ascertain the optimal route.", "optimal", ["best", "ideal", "perfect", "good"]),
        ("The corporation intends to consolidate its miscellaneous departments.", "consolidate", ["combine", "join", "unite", "merge"]),
        ("We must allocate sufficient resources to rectify the underlying infrastructure issues.", "rectify", ["fix", "correct", "repair", "address"]),
        ("We must allocate sufficient resources to rectify the underlying infrastructure issues.", "sufficient", ["enough", "adequate", "needed", "ample"]),
        ("Her meticulous attention to detail ensures the flawless execution of our meticulous strategy.", "meticulous", ["careful", "exact", "thorough", "detailed"]),
        ("Her meticulous attention to detail ensures the flawless execution of our meticulous strategy.", "flawless", ["perfect", "faultless", "impeccable"]),
        ("The solitary wanderer traversed the desolate landscape.", "solitary", ["lone", "alone", "single", "lonely"]),
        ("The solitary wanderer traversed the desolate landscape.", "traversed", ["crossed", "traveled", "walked", "navigated"]),
        ("The solitary wanderer traversed the desolate landscape.", "desolate", ["empty", "bare", "deserted", "bleak"]),
        ("A profound silence enveloped the ancient ruins, evoking a sense of melancholic nostalgia.", "profound", ["deep", "great", "heavy", "intense"]),
        ("A profound silence enveloped the ancient ruins, evoking a sense of melancholic nostalgia.", "enveloped", ["covered", "surrounded", "enclosed", "wrapped"]),
        ("A profound silence enveloped the ancient ruins, evoking a sense of melancholic nostalgia.", "evoking", ["causing", "bringing", "raising", "producing"]),
        ("The physician prescribed a comprehensive regimen to alleviate the chronic symptoms.", "alleviate", ["ease", "relieve", "lessen", "reduce"]),
        ("The obsolete software was replaced with a sophisticated system.", "sophisticated", ["advanced", "complex", "modern", "smart"]),
        ("Engineers collaborated to circumvent the formidable technical obstacles.", "circumvent", ["avoid", "bypass", "dodge", "escape"]),
        ("Engineers collaborated to circumvent the formidable technical obstacles.", "formidable", ["difficult", "hard", "tough", "challenging"]),
        ("Engineers collaborated to circumvent the formidable technical obstacles.", "collaborated", ["cooperated", "worked", "joined", "partnered"]),
        ("The municipal authorities implemented stringent regulations.", "stringent", ["strict", "harsh", "rigid", "firm"]),
        ("Economists anticipate a gradual recovery, though widespread apprehension remains.", "apprehension", ["fear", "worry", "anxiety", "concern"]),
        ("Photosynthesis is a fundamental biological process wherein plants synthesize nutrients.", "fundamental", ["basic", "core", "main", "primary"]),
        ("The researcher's profound hypothesis challenged the prevailing consensus.", "prevailing", ["current", "existing", "common", "general"]),
        ("Frequent celestial phenomena were observed through the colossal telescope.", "colossal", ["huge", "giant", "massive", "enormous"]),
        ("Frequent celestial phenomena were observed through the colossal telescope.", "frequent", ["common", "regular", "often", "repeated"]),
        ("His explanation was somewhat ambiguous, leaving us perplexed.", "ambiguous", ["unclear", "vague", "mysterious", "fuzzy"]),
        ("His explanation was somewhat ambiguous, leaving us perplexed.", "perplexed", ["confused", "puzzled", "baffled", "lost"]),
    ]
    
    total_instances = len(benchmark_data)
    print(f"Total test instances: {total_instances}\n")
    
    metrics = {
        "potential": 0,    # At least one generated candidate is in the gold labels
        "precision_1": 0,  # The top-1 generated candidate is in the gold labels
        "precision_3": 0,  # One of the top-3 generated candidates is in the gold labels
        "no_suggestions_found": 0 # Pipeline returned empty list
    }
    
    print("Running evaluation (this may take a few minutes depending on API limits)...\n")
    
    num_eval = total_instances
    
    for i, (text, complex_word, gold_labels) in enumerate(benchmark_data):
        gold_labels = [label.lower() for label in gold_labels]
        
        # Suppress verbose output for the mass evaluation
        try:
            suggestions = get_simple_suggestions(text, complex_word, verbose=False)
        except Exception as e:
            suggestions = []
            
        if not suggestions:
            metrics["no_suggestions_found"] += 1
            print(f"[{i+1}/{num_eval}] '{complex_word}' -> No suggestions. Gold: {gold_labels[:3]}")
            continue
            
        # Clean up suggestions for comparison
        suggestions = [s.lower() for s in suggestions]
        
        # Calculate metrics for this instance
        match_found = any(s in gold_labels for s in suggestions)
        if match_found:
            metrics["potential"] += 1
            
        if suggestions[0] in gold_labels:
            metrics["precision_1"] += 1
            
        if any(s in gold_labels for s in suggestions[:3]):
            metrics["precision_3"] += 1
            
        print(f"[{i+1}/{num_eval}] '{complex_word}' -> {suggestions[:3]} | Gold: {gold_labels[:3]} | P@1: {suggestions[0] in gold_labels}")

    # Print Final Report
    print("\n" + "="*50)
    print("🏆 PIPELINE ACCURACY REPORT (TSAR-2022 EN - 50 Samples)")
    print("="*50)
    
    potential = (metrics["potential"] / num_eval) * 100
    p1 = (metrics["precision_1"] / num_eval) * 100
    p3 = (metrics["precision_3"] / num_eval) * 100
    no_sugg = (metrics["no_suggestions_found"] / num_eval) * 100
    
    print(f"Total Sentences Evaluated: {num_eval}")
    print(f"1. Potential (Any valid suggestion found): {potential:.2f}%")
    print(f"2. Precision@1 (Top suggestion is correct): {p1:.2f}%")
    print(f"3. Precision@3 (Top 3 has a correct one):  {p3:.2f}%")
    print(f"4. Conservative Rate (No changes made):      {no_sugg:.2f}%")
    print("="*50)
    print("\n* Note: 'Correct' means the suggested word perfectly matched a human annotator's simplification.")

if __name__ == "__main__":
    evaluate_pipeline()

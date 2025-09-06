#!/usr/bin/env python3
"""
Simple Creative Writing Demo - No PyTorch dependencies
"""

import random

class SimpleCreativeWriting:
    def __init__(self):
        self.story_templates = [
            "Once upon a time in a digital realm, {character} discovered {object} that could {action}. This led to {consequence}, and ultimately {ending}.",
            "In the year {year}, {character} found themselves in {location} where {event} was happening. They decided to {decision}, which resulted in {outcome}.",
            "The {adjective} {character} had always dreamed of {goal}. One day, while {activity}, they encountered {obstacle} but overcame it by {solution}."
        ]
        
        self.elements = {
            'character': ['a brave explorer', 'a curious scientist', 'a wise sage', 'a young adventurer', 'a mysterious stranger'],
            'object': ['an ancient artifact', 'a glowing crystal', 'a magical book', 'a strange device', 'a hidden key'],
            'action': ['transport them through time', 'reveal hidden truths', 'grant special powers', 'open portals', 'communicate with spirits'],
            'consequence': ['they met their future self', 'the world began to change', 'they gained new abilities', 'ancient secrets were revealed', 'they found their true purpose'],
            'ending': ['they became a legend', 'they saved their world', 'they found inner peace', 'they discovered their destiny', 'they changed history'],
            'year': ['2045', '2087', '2156', '2234', '2301'],
            'location': ['a floating city', 'an underwater colony', 'a space station', 'a virtual reality', 'a parallel dimension'],
            'event': ['a technological revolution', 'first contact with aliens', 'a time anomaly', 'an AI awakening', 'a dimensional rift'],
            'decision': ['investigate the phenomenon', 'join the resistance', 'seek ancient wisdom', 'embrace the change', 'protect the innocent'],
            'outcome': ['a new era of peace', 'unexpected alliances', 'hidden powers awakening', 'the truth being revealed', 'a better future'],
            'adjective': ['determined', 'brilliant', 'courageous', 'innovative', 'visionary'],
            'goal': ['exploring the stars', 'solving ancient mysteries', 'creating perfect harmony', 'discovering new worlds', 'unlocking human potential'],
            'activity': ['studying old texts', 'experimenting with technology', 'meditating in nature', 'exploring ruins', 'helping others'],
            'obstacle': ['a powerful enemy', 'a complex puzzle', 'their own fears', 'a moral dilemma', 'a seemingly impossible task'],
            'solution': ['trusting their instincts', 'working with others', 'thinking creatively', 'staying true to their values', 'never giving up']
        }
        
        print("✅ Simple Creative Writing AI ready!")
    
    def generate_story(self, prompt="", style="adventure"):
        template = random.choice(self.story_templates)
        
        # Fill template with random elements
        story = template
        for key, values in self.elements.items():
            if f'{{{key}}}' in story:
                story = story.replace(f'{{{key}}}', random.choice(values))
        
        if prompt:
            story = f"{prompt} {story}"
        
        return {
            'story': story,
            'prompt': prompt,
            'style': style,
            'word_count': len(story.split())
        }

def main():
    print("=" * 60)
    print("✍️ CREATIVE WRITING AI DEMO")
    print("=" * 60)
    
    writer = SimpleCreativeWriting()
    
    print("\n📚 Story Generation Demo:")
    print("-" * 40)
    
    prompt = "Once upon a time in a digital realm,"
    print(f"📝 Prompt: {prompt}")
    print(f"🎭 Style: sci-fi")
    
    result = writer.generate_story(prompt, "sci-fi")
    
    print(f"\n📖 Generated Story:")
    print(f"{result['story']}")
    print(f"\n📊 Story Stats:")
    print(f"   • Word count: {result['word_count']}")
    print(f"   • Style: {result['style']}")
    
    print("\n🎨 Additional Examples:")
    print("-" * 40)
    
    for i in range(2):
        example = writer.generate_story()
        print(f"\n📖 Story {i+1}:")
        print(f"{example['story']}")

if __name__ == "__main__":
    main()

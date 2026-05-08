from .dynamic_multiuser import dynamic_multiuser
import os

class json_file_procurer(dynamic_multiuser):
    def _load(self, **kwargs):
        filename = kwargs.get('storagename')
        if not filename: filename = "imputed_54users_filtered.json" # Default
        

        if not filename.endswith('.json'): filename += '.json'
        # Look in storage first
        file_path = f"presence_prediction/data/local_data/storage/{filename}"
        if not os.path.exists(file_path): file_path = filename # Check absolute
        
        print(f"Loading: {file_path}")
        with open(file_path, 'r') as f: return f.read()
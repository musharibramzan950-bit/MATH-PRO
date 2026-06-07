"""History API routes"""
from flask import Blueprint, jsonify, request
import json, os

history_bp = Blueprint('history', __name__)
HISTORY_FILE = 'data/history.json'

def _load():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE) as f: return json.load(f)
        except: return []
    return []

def _save(h):
    os.makedirs('data', exist_ok=True)
    with open(HISTORY_FILE, 'w') as f: json.dump(h, f, indent=2)

@history_bp.route('/', methods=['GET'])
def get_history():
    history = _load()
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 20))
    start = (page-1)*per_page
    return jsonify({'history': history[start:start+per_page], 'total': len(history), 'page': page})

@history_bp.route('/<item_id>', methods=['GET'])
def get_item(item_id):
    history = _load()
    for item in history:
        if item['id'] == item_id:
            return jsonify(item)
    return jsonify({'error': 'Not found'}), 404

@history_bp.route('/<item_id>', methods=['DELETE'])
def delete_item(item_id):
    history = _load()
    history = [h for h in history if h['id'] != item_id]
    _save(history)
    return jsonify({'success': True})

@history_bp.route('/clear', methods=['DELETE'])
def clear_history():
    _save([])
    return jsonify({'success': True})

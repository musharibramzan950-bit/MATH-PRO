"""Solver API routes"""
from flask import Blueprint, request, jsonify
import logging, json, os, uuid
from datetime import datetime
from backend.utils.math_engine import solve, auto_detect, MATH_TYPES

solver_bp = Blueprint('solver', __name__)
logger = logging.getLogger(__name__)

HISTORY_FILE = 'data/history.json'

def _load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE) as f:
                return json.load(f)
        except:
            return []
    return []

def _save_history(history):
    os.makedirs('data', exist_ok=True)
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=2)

@solver_bp.route('/solve', methods=['POST'])
def solve_problem():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        problem = data.get('problem', '').strip()
        math_type = data.get('math_type', 'auto-detect')
        if not problem:
            return jsonify({'error': 'Problem cannot be empty'}), 400
        result = solve(problem, math_type)
        # Save to history
        entry = {
            'id': str(uuid.uuid4()),
            'problem': problem,
            'math_type': result.get('detected_type', math_type),
            'answer': result.get('answer', ''),
            'timestamp': datetime.now().isoformat(),
            'result': result
        }
        history = _load_history()
        history.insert(0, entry)
        history = history[:100]  # keep last 100
        _save_history(history)
        return jsonify({'success': True, 'id': entry['id'], **result})
    except Exception as e:
        logger.error(f"Solver error: {e}")
        return jsonify({'error': str(e)}), 500

@solver_bp.route('/detect', methods=['POST'])
def detect_type():
    data = request.get_json()
    problem = data.get('problem', '')
    detected = auto_detect(problem)
    return jsonify({'detected_type': detected})

@solver_bp.route('/types', methods=['GET'])
def get_types():
    return jsonify({'types': MATH_TYPES})

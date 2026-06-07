import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from backend.app import app
if __name__ == '__main__':
    os.makedirs('data', exist_ok=True)
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_DEBUG', 'false').lower() == 'true'
    print(f"🚀 MathSolver Pro running at http://localhost:{port}")
    app.run(host='0.0.0.0', port=port, debug=debug)

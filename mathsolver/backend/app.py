"""
MathSolver Pro - Main Flask Application
Production-grade math solver with step-by-step solutions
"""

from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS
import os, json, logging, traceback
from datetime import datetime
from backend.routes.solver import solver_bp
from backend.routes.history import history_bp
from backend.routes.export import export_bp

def create_app():
    app = Flask(__name__,
        template_folder='../frontend/templates',
        static_folder='../frontend/static'
    )
    app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'mathsolver-dev-key-2024')
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
    app.config['HISTORY_FILE'] = os.getenv('HISTORY_FILE', 'data/history.json')

    CORS(app, origins=['*'])

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
    )

    app.register_blueprint(solver_bp, url_prefix='/api/solver')
    app.register_blueprint(history_bp, url_prefix='/api/history')
    app.register_blueprint(export_bp, url_prefix='/api/export')

    @app.route('/')
    def index():
        return render_template('index.html')

    @app.route('/health')
    def health():
        return jsonify({'status': 'ok', 'timestamp': datetime.now().isoformat()})

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({'error': 'Not found'}), 404

    @app.errorhandler(500)
    def server_error(e):
        logging.error(traceback.format_exc())
        return jsonify({'error': 'Internal server error'}), 500

    return app

app = create_app()

if __name__ == '__main__':
    os.makedirs('data', exist_ok=True)
    app.run(debug=os.getenv('FLASK_DEBUG', 'false').lower() == 'true', port=5000, host='0.0.0.0')

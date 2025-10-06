from src.api import app

# WSGI entrypoint for Gunicorn/Passenger
if __name__ == '__main__':
    app.run()

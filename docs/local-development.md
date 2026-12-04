# Local development

Run the API and web app in separate terminals. Use synthetic or de-identified data only after data workflows are implemented. Never commit `.env` files, patient files, datasets, or model artifacts.

The backend owns validation and safe error responses. The frontend may provide early form feedback, but it must not be treated as the security boundary.

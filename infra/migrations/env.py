from alembic import context

from services.api.db import engine, meta

if context.is_offline_mode():
    context.configure(url=engine.url,target_metadata=meta,literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    with engine.connect() as con:
        context.configure(connection=con,target_metadata=meta,render_as_batch=True)
        with context.begin_transaction():
            context.run_migrations()

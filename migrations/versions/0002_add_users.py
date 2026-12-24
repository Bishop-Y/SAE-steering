import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("username", sa.String(32), nullable=False, unique=True),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.add_column(
        "generations", sa.Column("user_id", sa.Integer(), nullable=True)
    )
    op.create_foreign_key(
        "fk_generations_user_id", "generations", "users", ["user_id"], ["id"]
    )
    op.create_index("ix_generations_user_id", "generations", ["user_id"])


def downgrade() -> None:
    op.drop_index("ix_generations_user_id", table_name="generations")
    op.drop_constraint("fk_generations_user_id", "generations", type_="foreignkey")
    op.drop_column("generations", "user_id")
    op.drop_table("users")
